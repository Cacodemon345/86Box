/*
 * 86Box    A hypervisor and IBM PC system emulator that specializes in
 *          running old operating systems and software designed for IBM
 *          PC systems and compatibles from 1981 through fairly recent
 *          system designs based on the PCI bus.
 *
 *          This file is part of the 86Box distribution.
 *
 *          Emulation of the Philips FM1236 desktop video & FM radio
 *          module (system M/N), as fitted to the 3dfx Voodoo3 3500 TV
 *          (NTSC).
 *
 *          Only the I2C-bus control part of the module is emulated: the
 *          PLL tuning IC with its divider, control and ports bytes, and
 *          the status byte. There is no RF input, so no picture or sound
 *          comes out of the module; the PLL still locks to any frequency
 *          its selected band can reach, and the A/D converter reports a
 *          centred AFC and a zero RF level.
 *
 *          Relevant literature:
 *
 *          [1] Philips Components, "FM1236 Desktop video & FM radio
 *              module system M, N", Preliminary specification,
 *              1997 Feb 03.
 *
 * Authors: Cacodemon345
 *
 *          Copyright 2026 Cacodemon345.
 */
#include <stdarg.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define HAVE_STDARG_H
#include <wchar.h>
#include <86box/86box.h>
#include <86box/i2c.h>
#include <86box/vid_tuner_fm1236.h>
#include <86box/plat_unused.h>

/* Control information byte 1 (datasheet p. 13). */
#define CB_FIXED 0x80 /* always 1; tells it apart from divider byte 1 */
#define CB_CP    0x40 /* charge pump: 1 = fast tuning */
#define CB_T2    0x20
#define CB_T1    0x10
#define CB_T0    0x08
#define CB_RSA   0x04
#define CB_RSB   0x02
#define CB_OS    0x01 /* 1 = charge pump high impedance, PLL disabled */

/* Status byte (datasheet p. 15). */
#define SB_POR   0x80
#define SB_FL    0x40

/* Intermediate frequencies in kHz (datasheet p. 3). */
#define IF_PICTURE_KHZ 45750
#define IF_FM_KHZ      10700

enum {
    BAND_NONE = 0,
    BAND_FM,
    BAND_LOW,
    BAND_MID,
    BAND_HIGH
};

enum {
    EXPECT_FIRST = 0, /* first byte of a pair: divider byte 1 or control byte */
    EXPECT_DB2,
    EXPECT_PB,
    EXPECT_NONE       /* read transfer, or stray bytes */
};

typedef struct fm1236_t {
    void   *i2c;
    uint8_t addr;

    uint8_t expect;
    uint8_t reading;

    uint8_t db1;
    uint8_t db2;
    uint8_t cb;
    uint8_t pb;

    uint8_t por;
    uint8_t div_set; /* the divider was written since power-on */
} fm1236_t;

#ifdef ENABLE_FM1236_LOG
int fm1236_do_log = ENABLE_FM1236_LOG;

static void
fm1236_log(const char *fmt, ...)
{
    va_list ap;

    if (fm1236_do_log) {
        va_start(ap, fmt);
        pclog_ex(fmt, ap);
        va_end(ap);
    }
}
#else
#    define fm1236_log(fmt, ...)
#endif

/* Band switching from P7-P4 and P2 of the ports byte (datasheet p. 14). */
static int
fm1236_band(const fm1236_t *dev)
{
    switch (dev->pb & 0xf0) {
        case 0xa0:
            return (dev->pb & 0x04) ? BAND_FM : BAND_LOW;
        case 0x90:
            return BAND_MID;
        case 0x30:
            return BAND_HIGH;
        default:
            return BAND_NONE;
    }
}

/* Step size from RSA and RSB, in Hz (datasheet p. 14). */
static uint32_t
fm1236_step_hz(const fm1236_t *dev)
{
    if (!(dev->cb & CB_RSB))
        return 50000;
    return (dev->cb & CB_RSA) ? 62500 : 31250;
}

/* Oscillator frequency in kHz: N times the step size (datasheet p. 13). */
static uint32_t
fm1236_osc_khz(const fm1236_t *dev)
{
    uint32_t n = ((dev->db1 & 0x7f) << 8) | dev->db2;

    return (uint32_t) (((uint64_t) n * fm1236_step_hz(dev)) / 1000);
}

/* The loop is in lock when the PLL is enabled, a divider has been
   programmed and the oscillator of the selected band can reach the
   requested frequency. The band limits are the frequency ranges of the
   general characteristics table plus the guaranteed margins (datasheet
   p. 10). The lock-in time of at most 150 ms is not modeled. */
static int
fm1236_locked(const fm1236_t *dev)
{
    int32_t rf;
    int32_t lo;
    int32_t hi;

    if (!dev->div_set || (dev->cb & CB_OS))
        return 0;

    switch (fm1236_band(dev)) {
        case BAND_FM:
            rf = (int32_t) fm1236_osc_khz(dev) - IF_FM_KHZ;
            lo = 76000 - 3000;
            hi = 108000 + 3000;
            break;
        case BAND_LOW:
            rf = (int32_t) fm1236_osc_khz(dev) - IF_PICTURE_KHZ;
            lo = 55250 - 1500;
            hi = 157250 + 1500;
            break;
        case BAND_MID:
            rf = (int32_t) fm1236_osc_khz(dev) - IF_PICTURE_KHZ;
            lo = 163250 - 3000;
            hi = 451250 + 3000;
            break;
        case BAND_HIGH:
            rf = (int32_t) fm1236_osc_khz(dev) - IF_PICTURE_KHZ;
            lo = 457250 - 3000;
            hi = 801250 + 3000;
            break;
        default:
            return 0;
    }

    return (rf >= lo) && (rf <= hi);
}

/* The 5-level A/D converter (datasheet pp. 12, 14). In FM radio mode with
   the RIF setting (P3-P0 = 0100) it reads the RF input level, which is
   zero with nothing connected; otherwise it reads the AFC, which is
   reported centred (02, 0 kHz). */
static uint8_t
fm1236_adc(const fm1236_t *dev)
{
    if ((fm1236_band(dev) == BAND_FM) && ((dev->pb & 0x0f) == 0x04))
        return 0;

    return 2;
}

static uint8_t
fm1236_status(const fm1236_t *dev)
{
    uint8_t ret = 0;

    if (dev->por)
        ret |= SB_POR;
    if (fm1236_locked(dev))
        ret |= SB_FL;
    ret |= (dev->pb & 0x07) << 3; /* I2-I0: levels of ports P2-P0 */
    ret |= fm1236_adc(dev);

    return ret;
}

static uint8_t
fm1236_i2c_start(UNUSED(void *bus), UNUSED(uint8_t addr), uint8_t read, void *priv)
{
    fm1236_t *dev = (fm1236_t *) priv;

    dev->reading = read;
    dev->expect  = read ? EXPECT_NONE : EXPECT_FIRST;

    return 1;
}

static uint8_t
fm1236_i2c_read(UNUSED(void *bus), UNUSED(uint8_t addr), void *priv)
{
    const fm1236_t *dev = (fm1236_t *) priv;
    uint8_t         ret = fm1236_status(dev);

    fm1236_log("FM1236: read status = %02X\n", ret);

    return ret;
}

/* After the address byte, a byte with bit 7 clear starts a divider pair
   (DB1, DB2) and a byte with bit 7 set starts a control pair (CB, PB);
   pairs may follow one another in either order (datasheet pp. 13, 15). */
static uint8_t
fm1236_i2c_write(UNUSED(void *bus), UNUSED(uint8_t addr), uint8_t data, void *priv)
{
    fm1236_t *dev = (fm1236_t *) priv;

    switch (dev->expect) {
        case EXPECT_FIRST:
            if (data & CB_FIXED) {
                dev->cb     = data;
                dev->expect = EXPECT_PB;
                fm1236_log("FM1236: control byte = %02X (CP=%d T=%d RS=%d%d OS=%d)\n",
                           data, !!(data & CB_CP), (data >> 3) & 7,
                           !!(data & CB_RSA), !!(data & CB_RSB), data & CB_OS);
            } else {
                dev->db1    = data;
                dev->expect = EXPECT_DB2;
            }
            break;

        case EXPECT_DB2:
            dev->db2     = data;
            dev->div_set = 1;
            dev->expect  = EXPECT_FIRST;
            fm1236_log("FM1236: divider = %04X (osc %u kHz)\n",
                       ((dev->db1 & 0x7f) << 8) | dev->db2, fm1236_osc_khz(dev));
            break;

        case EXPECT_PB:
            dev->pb     = data;
            dev->expect = EXPECT_FIRST;
            fm1236_log("FM1236: ports byte = %02X (band %d)\n", data, fm1236_band(dev));
            break;

        default:
            break;
    }

    return 1;
}

static void
fm1236_i2c_stop(UNUSED(void *bus), UNUSED(uint8_t addr), void *priv)
{
    fm1236_t *dev = (fm1236_t *) priv;

    /* POR is reset when an end of data is detected by the PLL IC, that is
       at the end of a read transfer (datasheet p. 15, note 1). */
    if (dev->reading)
        dev->por = 0;

    dev->reading = 0;
    dev->expect  = EXPECT_FIRST;
}

void *
fm1236_init(void *i2c, uint8_t addr)
{
    fm1236_t *dev = (fm1236_t *) calloc(1, sizeof(fm1236_t));

    dev->i2c  = i2c;
    dev->addr = addr;
    dev->por  = 1;

    i2c_sethandler(dev->i2c, dev->addr, 1,
                   fm1236_i2c_start, fm1236_i2c_read, fm1236_i2c_write, fm1236_i2c_stop, dev);

    return dev;
}

void
fm1236_close(void *priv)
{
    fm1236_t *dev = (fm1236_t *) priv;

    if (!dev)
        return;

    i2c_removehandler(dev->i2c, dev->addr, 1,
                      fm1236_i2c_start, fm1236_i2c_read, fm1236_i2c_write, fm1236_i2c_stop, dev);

    free(dev);
}

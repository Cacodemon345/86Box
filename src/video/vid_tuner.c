/*
 * 86Box    A hypervisor and IBM PC system emulator that specializes in
 *          running old operating systems and software designed for IBM
 *          PC systems and compatibles from 1981 through fairly recent
 *          system designs based on the PCI bus.
 *
 *          This file is part of the 86Box distribution.
 *
 *          Emulation of I2C-controlled PLL TV tuner modules, as
 *          fitted to the 3dfx Voodoo3 3500 TV:
 *
 *          - Philips FM1236, desktop video & FM radio module, system
 *            M/N (NTSC card);
 *          - Samsung TCPM9091PD27, system B/G (PAL card).
 *
 *          Both drive a Philips-style PLL tuning IC with the same
 *          telegram format: divider, control and ports bytes, and a
 *          status byte. Only that I2C-bus control part is emulated.
 *          There is no RF input, so no picture or sound comes out of the
 *          module; the PLL still locks to any frequency its selected band
 *          can reach, and the A/D converter reports a centred AFC and a
 *          zero RF level.
 *
 *          Relevant literature:
 *
 *          [1] Philips Components, "FM1236 Desktop video & FM radio
 *              module system M, N", Preliminary specification,
 *              1997 Feb 03.
 *
 *          [2] No datasheet was available for the TCPM9091PD27. Its
 *              control byte (0x8E) and band bytes (A0/90/30, split at
 *              169 and 464 MHz) are those the Linux tuner-simple driver
 *              uses for it (tuner-types.c, TUNER_SAMSUNG_PAL_TCPM9091PD27);
 *              the band edges below are the CCIR B/G channel plan.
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
#include <86box/vid_tuner.h>
#include <86box/plat_unused.h>

/* Control information byte 1 ([1] p. 13). */
#define CB_FIXED 0x80 /* always 1; tells it apart from divider byte 1 */
#define CB_CP    0x40 /* charge pump: 1 = fast tuning */
#define CB_T2    0x20
#define CB_T1    0x10
#define CB_T0    0x08
#define CB_RSA   0x04
#define CB_RSB   0x02
#define CB_OS    0x01 /* 1 = charge pump high impedance, PLL disabled */

/* Status byte ([1] p. 15). */
#define SB_POR   0x80
#define SB_FL    0x40

/* FM radio intermediate frequency in kHz ([1] p. 3). */
#define IF_FM_KHZ 10700

enum {
    BAND_NONE = 0,
    BAND_FM,
    BAND_LOW,
    BAND_MID,
    BAND_HIGH,
    BAND_MAX
};

typedef struct tuner_model_t {
    const char *name;
    int32_t     if_khz;          /* picture carrier IF */
    int         has_fm;
    int32_t     lo_khz[BAND_MAX]; /* reachable RF range per band, */
    int32_t     hi_khz[BAND_MAX]; /* margins included */
} tuner_model_t;

static const tuner_model_t tuner_models[] = {
    [TUNER_PHILIPS_FM1236] = {
        /* Frequency ranges plus guaranteed margins, [1] p. 10. */
        .name   = "Philips FM1236",
        .if_khz = 45750,
        .has_fm = 1,
        .lo_khz = { [BAND_FM] = 76000 - 3000, [BAND_LOW] = 55250 - 1500,
                    [BAND_MID] = 163250 - 3000, [BAND_HIGH] = 457250 - 3000 },
        .hi_khz = { [BAND_FM] = 108000 + 3000, [BAND_LOW] = 157250 + 1500,
                    [BAND_MID] = 451250 + 3000, [BAND_HIGH] = 801250 + 3000 },
    },
    [TUNER_SAMSUNG_TCPM9091PD27] = {
        /* E2-S10, S11-S41, E21-E69; 38.9 MHz B/G picture IF. */
        .name   = "Samsung TCPM9091PD27",
        .if_khz = 38900,
        .has_fm = 0,
        .lo_khz = { [BAND_LOW] = 48250 - 1500, [BAND_MID] = 175250 - 3000,
                    [BAND_HIGH] = 471250 - 3000 },
        .hi_khz = { [BAND_LOW] = 168250 + 1500, [BAND_MID] = 463250 + 3000,
                    [BAND_HIGH] = 855250 + 3000 },
    },
};

enum {
    EXPECT_FIRST = 0, /* first byte of a pair: divider byte 1 or control byte */
    EXPECT_DB2,
    EXPECT_PB,
    EXPECT_NONE       /* read transfer, or stray bytes */
};

typedef struct tuner_t {
    void                *i2c;
    uint8_t              addr;
    const tuner_model_t *model;

    uint8_t expect;
    uint8_t reading;

    uint8_t db1;
    uint8_t db2;
    uint8_t cb;
    uint8_t pb;

    uint8_t por;
    uint8_t div_set; /* the divider was written since power-on */
} tuner_t;

#ifdef ENABLE_TUNER_LOG
int tuner_do_log = ENABLE_TUNER_LOG;

static void
tuner_log(const char *fmt, ...)
{
    va_list ap;

    if (tuner_do_log) {
        va_start(ap, fmt);
        pclog_ex(fmt, ap);
        va_end(ap);
    }
}
#else
#    define tuner_log(fmt, ...)
#endif

/* Band switching from P7-P4 and P2 of the ports byte ([1] p. 14). */
static int
tuner_band(const tuner_t *dev)
{
    switch (dev->pb & 0xf0) {
        case 0xa0:
            return (dev->model->has_fm && (dev->pb & 0x04)) ? BAND_FM : BAND_LOW;
        case 0x90:
            return BAND_MID;
        case 0x30:
            return BAND_HIGH;
        default:
            return BAND_NONE;
    }
}

/* Step size from RSA and RSB, in Hz ([1] p. 14). */
static uint32_t
tuner_step_hz(const tuner_t *dev)
{
    if (!(dev->cb & CB_RSB))
        return 50000;
    return (dev->cb & CB_RSA) ? 62500 : 31250;
}

/* Oscillator frequency in kHz: N times the step size ([1] p. 13). */
static uint32_t
tuner_osc_khz(const tuner_t *dev)
{
    uint32_t n = ((dev->db1 & 0x7f) << 8) | dev->db2;

    return (uint32_t) (((uint64_t) n * tuner_step_hz(dev)) / 1000);
}

/* The loop is in lock when the PLL is enabled, a divider has been
   programmed and the oscillator of the selected band can reach the
   requested frequency. The lock-in time (at most 150 ms on the FM1236)
   is not modeled. */
static int
tuner_locked(const tuner_t *dev)
{
    int     band = tuner_band(dev);
    int32_t rf;

    if (!dev->div_set || (dev->cb & CB_OS) || (band == BAND_NONE))
        return 0;

    rf = (int32_t) tuner_osc_khz(dev) - ((band == BAND_FM) ? IF_FM_KHZ : dev->model->if_khz);

    return (rf >= dev->model->lo_khz[band]) && (rf <= dev->model->hi_khz[band]);
}

/* The 5-level A/D converter ([1] pp. 12, 14). In FM radio mode with the
   RIF setting (P3-P0 = 0100) it reads the RF input level, which is zero
   with nothing connected; otherwise it reads the AFC, which is reported
   centred (02, 0 kHz). */
static uint8_t
tuner_adc(const tuner_t *dev)
{
    if ((tuner_band(dev) == BAND_FM) && ((dev->pb & 0x0f) == 0x04))
        return 0;

    return 2;
}

static uint8_t
tuner_status(const tuner_t *dev)
{
    uint8_t ret = 0;

    if (dev->por)
        ret |= SB_POR;
    if (tuner_locked(dev))
        ret |= SB_FL;
    ret |= (dev->pb & 0x07) << 3; /* I2-I0: levels of ports P2-P0 */
    ret |= tuner_adc(dev);

    return ret;
}

static uint8_t
tuner_i2c_start(UNUSED(void *bus), UNUSED(uint8_t addr), uint8_t read, void *priv)
{
    tuner_t *dev = (tuner_t *) priv;

    dev->reading = read;
    dev->expect  = read ? EXPECT_NONE : EXPECT_FIRST;

    return 1;
}

static uint8_t
tuner_i2c_read(UNUSED(void *bus), UNUSED(uint8_t addr), void *priv)
{
    const tuner_t *dev = (tuner_t *) priv;
    uint8_t         ret = tuner_status(dev);

    tuner_log("%s: read status = %02X\n", dev->model->name, ret);

    return ret;
}

/* After the address byte, a byte with bit 7 clear starts a divider pair
   (DB1, DB2) and a byte with bit 7 set starts a control pair (CB, PB);
   pairs may follow one another in either order ([1] pp. 13, 15). */
static uint8_t
tuner_i2c_write(UNUSED(void *bus), UNUSED(uint8_t addr), uint8_t data, void *priv)
{
    tuner_t *dev = (tuner_t *) priv;

    switch (dev->expect) {
        case EXPECT_FIRST:
            if (data & CB_FIXED) {
                dev->cb     = data;
                dev->expect = EXPECT_PB;
                tuner_log("%s: control byte = %02X (CP=%d T=%d RS=%d%d OS=%d)\n",
                          dev->model->name, data, !!(data & CB_CP), (data >> 3) & 7,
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
            tuner_log("%s: divider = %04X (osc %u kHz)\n", dev->model->name,
                      ((dev->db1 & 0x7f) << 8) | dev->db2, tuner_osc_khz(dev));
            break;

        case EXPECT_PB:
            dev->pb     = data;
            dev->expect = EXPECT_FIRST;
            tuner_log("%s: ports byte = %02X (band %d)\n", dev->model->name, data, tuner_band(dev));
            break;

        default:
            break;
    }

    return 1;
}

static void
tuner_i2c_stop(UNUSED(void *bus), UNUSED(uint8_t addr), void *priv)
{
    tuner_t *dev = (tuner_t *) priv;

    /* POR is reset when an end of data is detected by the PLL IC, that is
       at the end of a read transfer ([1] p. 15, note 1). */
    if (dev->reading)
        dev->por = 0;

    dev->reading = 0;
    dev->expect  = EXPECT_FIRST;
}

void *
tuner_init(void *i2c, uint8_t addr, int model)
{
    tuner_t *dev = (tuner_t *) calloc(1, sizeof(tuner_t));

    dev->i2c   = i2c;
    dev->addr  = addr;
    dev->model = &tuner_models[model];
    dev->por  = 1;

    i2c_sethandler(dev->i2c, dev->addr, 1,
                   tuner_i2c_start, tuner_i2c_read, tuner_i2c_write, tuner_i2c_stop, dev);

    return dev;
}

void
tuner_close(void *priv)
{
    tuner_t *dev = (tuner_t *) priv;

    if (!dev)
        return;

    i2c_removehandler(dev->i2c, dev->addr, 1,
                      tuner_i2c_start, tuner_i2c_read, tuner_i2c_write, tuner_i2c_stop, dev);

    free(dev);
}

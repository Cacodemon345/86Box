/*
 * 86Box     A hypervisor and IBM PC system emulator that specializes in
 *           running old operating systems and software designed for IBM
 *           PC systems and compatibles from 1981 through fairly recent
 *           system designs based on the PCI bus.
 *
 *           This file is part of the 86Box distribution.
 *
 *           Tekram IrMate IR-210B serial IrDA dongle emulation.
 *
 *           Protocol (per Linux tekram-sir):
 *             - DTR=0, RTS=0: powered off (resets to 9600 bps)
 *             - DTR=0, RTS=1: reset to 9600 bps
 *             - DTR=1, RTS=0: command mode (TX byte & 0x0f selects speed):
 *                 0x00=115200, 0x01=57600, 0x02=38400, 0x03=19200,
 *                 0x04=9600, 0x08=2400 (bit 0x10 selects pulse width)
 *             - DTR=1, RTS=1: active data mode
 *
 * Authors:  Cacodemon345
 *
 *           Copyright 2026 Cacodemon345.
 */
#include <stdarg.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <wchar.h>
#define HAVE_STDARG_H
#include <86box/86box.h>
#include <86box/device.h>
#include <86box/timer.h>
#include <86box/char.h>
#include <86box/log.h>
#include <86box/plat.h>
#include <86box/fifo8.h>
#include <86box/irda.h>

#define TEKRAM_FIFO_SIZE 0x10000
#define TEKRAM_CHAR_BITS 10.0

#define TEKRAM_115200 0x00
#define TEKRAM_57600  0x01
#define TEKRAM_38400  0x02
#define TEKRAM_19200  0x03
#define TEKRAM_9600   0x04
#define TEKRAM_2400   0x08
#define TEKRAM_SPEED_MASK 0x0f

typedef struct tekram_t {
    irda_device_t irda;
    void         *log;
    char_port_t  *port;
    pc_timer_t    timer;

    int      active;
    int      cmd_mode;
    int      baud;
    double   char_period;
    uint32_t rx_arrived;
    Fifo8    fifo;
} tekram_t;

#ifdef ENABLE_TEKRAM_LOG
int tekram_do_log = ENABLE_TEKRAM_LOG;

static void
tekram_log(void *priv, const char *fmt, ...)
{
    va_list ap;

    if (tekram_do_log) {
        va_start(ap, fmt);
        log_out(priv, fmt, ap);
        va_end(ap);
    }
}
#else
#    define tekram_log(priv, fmt, ...)
#endif

static int
tekram_rx_pending(tekram_t *dev)
{
    return (dev->char_period > 0.0) && (dev->rx_arrived < fifo8_num_used(&dev->fifo));
}

static void
tekram_restart_timer(tekram_t *dev)
{
    timer_stop(&dev->timer);

    if (tekram_rx_pending(dev))
        timer_on_auto(&dev->timer, dev->char_period);
}

static void
tekram_timer(void *priv)
{
    tekram_t *dev = (tekram_t *) priv;

    dev->rx_arrived++;

    if (tekram_rx_pending(dev))
        timer_on_auto(&dev->timer, dev->char_period);
}

static void
tekram_receive(void *priv, uint8_t data)
{
    tekram_t *dev = (tekram_t *) priv;

    if ((dev->char_period <= 0.0) || fifo8_is_full(&dev->fifo))
        return;

    fifo8_push(&dev->fifo, data);

    if (!timer_is_enabled(&dev->timer))
        timer_on_auto(&dev->timer, dev->char_period);
}

static size_t
tekram_read(uint8_t *buf, size_t len, void *priv)
{
    tekram_t *dev = (tekram_t *) priv;

    if ((len == 0) || (dev->rx_arrived == 0))
        return 0;

    buf[0] = fifo8_pop(&dev->fifo);
    dev->rx_arrived--;

    return 1;
}

static void
tekram_cmd_byte(tekram_t *dev, uint8_t val)
{
    switch (val & TEKRAM_SPEED_MASK) {
        case TEKRAM_115200:
            dev->baud = 115200;
            break;
        case TEKRAM_57600:
            dev->baud = 57600;
            break;
        case TEKRAM_38400:
            dev->baud = 38400;
            break;
        case TEKRAM_19200:
            dev->baud = 19200;
            break;
        case TEKRAM_9600:
            dev->baud = 9600;
            break;
        case TEKRAM_2400:
            dev->baud = 2400;
            break;
        default:
            return;
    }

    tekram_log(dev->log, "command %02X -> %i bps\n", val, dev->baud);
}

static size_t
tekram_write(uint8_t *buf, size_t len, void *priv)
{
    tekram_t *dev = (tekram_t *) priv;

    if (dev->cmd_mode) {
        for (size_t i = 0; i < len; i++)
            tekram_cmd_byte(dev, buf[i]);
        return len;
    }

    if (dev->char_period > 0.0) {
        for (size_t i = 0; i < len; i++)
            irda_broadcast_data(&dev->irda, buf[i]);
    }

    return len;
}

static uint32_t
tekram_status(void *priv)
{
    const tekram_t *dev = (tekram_t *) priv;

    return dev->active ? (CHAR_COM_CTS | CHAR_COM_DSR | CHAR_COM_DCD) : 0;
}

static void
tekram_control(uint32_t flags, void *priv)
{
    tekram_t  *dev     = (tekram_t *) priv;
    const int  dtr     = !!(flags & CHAR_COM_DTR);
    const int  rts     = !!(flags & CHAR_COM_RTS);
    const int  was_act = dev->active;
    double     new_per = 0.0;

    if (!dtr) {
        dev->active   = 0;
        dev->cmd_mode = 0;
        dev->baud     = 9600;
    } else if (!rts) {
        dev->active   = 0;
        dev->cmd_mode = 1;
    } else {
        dev->active   = 1;
        dev->cmd_mode = 0;
        new_per       = (1000000.0 / (double) dev->baud) * TEKRAM_CHAR_BITS;
    }

    if ((new_per == dev->char_period) && (was_act == dev->active))
        return;

    dev->char_period = new_per;

    if (!dtr && !rts) {
        fifo8_reset(&dev->fifo);
        dev->rx_arrived = 0;
    }

    if (dev->active) {
        tekram_log(dev->log, "active at %i bps\n", dev->baud);
    }

    tekram_restart_timer(dev);
    char_update_status(dev->port);
}

static void
tekram_reset(void *priv)
{
    tekram_t *dev = (tekram_t *) priv;

    fifo8_reset(&dev->fifo);
    dev->rx_arrived = 0;
    timer_stop(&dev->timer);
}

static void
tekram_speed_changed(void *priv)
{
    tekram_restart_timer((tekram_t *) priv);
}

static void *
tekram_init(UNUSED(const device_t *info))
{
    tekram_t *dev = (tekram_t *) calloc(1, sizeof(tekram_t));

    dev->baud = 9600;
    fifo8_create(&dev->fifo, TEKRAM_FIFO_SIZE);
    timer_add(&dev->timer, tekram_timer, dev, 0);

    dev->irda.baud_mask = IRDA_BAUD_9600 | IRDA_BAUD_19200 | IRDA_BAUD_38400 |
                          IRDA_BAUD_57600 | IRDA_BAUD_115200;
    dev->irda.write     = tekram_receive;
    dev->irda.priv      = dev;
    irda_register_device(&dev->irda);

    dev->port = char_attach(0, tekram_read, tekram_write, tekram_status,
                            tekram_control, NULL, dev);
    dev->log  = char_log_open(dev->port, "Tekram IR-210B");
    tekram_log(dev->log, "init()\n");

    irda_attach_configured_peer();

    return dev;
}

static void
tekram_close(void *priv)
{
    tekram_t *dev = (tekram_t *) priv;

    tekram_log(dev->log, "close()\n");

    timer_stop(&dev->timer);
    irda_unregister_device(&dev->irda);

    log_close(dev->log);
    fifo8_destroy(&dev->fifo);
    free(dev);
}

const device_t tekram_ir210b_device = {
    .name          = "Tekram IrMate IR-210B",
    .internal_name = "tekram_ir210b",
    .flags         = DEVICE_COM | DEVICE_HOTPLUG,
    .local         = 0,
    .init          = tekram_init,
    .close         = tekram_close,
    .reset         = tekram_reset,
    .available     = NULL,
    .speed_changed = tekram_speed_changed,
    .force_redraw  = NULL,
    .config        = irda_dongle_config
};

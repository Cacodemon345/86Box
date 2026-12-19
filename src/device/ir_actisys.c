/*
 * 86Box     A hypervisor and IBM PC system emulator that specializes in
 *           running old operating systems and software designed for IBM
 *           PC systems and compatibles from 1981 through fairly recent
 *           system designs based on the PCI bus.
 *
 *           This file is part of the 86Box distribution.
 *
 *           ACTiSYS IR-220L / IR-220L+ serial IrDA dongle emulation.
 *
 *           Protocol (per ACTiSYS spec / Linux actisys-sir):
 *             - DTR=0, RTS=0: powered off
 *             - DTR=0, RTS=1: reset to 9600 bps
 *             - DTR=1, RTS=1: active data mode
 *             - DTR=1, RTS=0 -> DTR=1, RTS=1 pulse: advance speed:
 *                 IR-220L : 9600 -> 19200 -> 57600 -> 115200 -> 9600
 *                 IR-220L+: 9600 -> 19200 -> 57600 -> 115200 -> 38400 -> 9600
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

#define ACTISYS_FIFO_SIZE 0x10000
#define ACTISYS_CHAR_BITS 10.0

static const int actisys_speeds[5] = { 9600, 19200, 57600, 115200, 38400 };

typedef struct actisys_t {
    irda_device_t irda;
    void         *log;
    char_port_t  *port;
    pc_timer_t    timer;

    int      is_plus;
    int      active;
    int      pulse_pending;
    int      speed_idx;
    double   char_period;
    uint32_t rx_arrived;
    Fifo8    fifo;
} actisys_t;

#ifdef ENABLE_ACTISYS_LOG
int actisys_do_log = ENABLE_ACTISYS_LOG;

static void
actisys_log(void *priv, const char *fmt, ...)
{
    va_list ap;

    if (actisys_do_log) {
        va_start(ap, fmt);
        log_out(priv, fmt, ap);
        va_end(ap);
    }
}
#else
#    define actisys_log(priv, fmt, ...)
#endif

static int
actisys_rx_pending(actisys_t *dev)
{
    return (dev->char_period > 0.0) && (dev->rx_arrived < fifo8_num_used(&dev->fifo));
}

static void
actisys_restart_timer(actisys_t *dev)
{
    timer_stop(&dev->timer);

    if (actisys_rx_pending(dev))
        timer_on_auto(&dev->timer, dev->char_period);
}

static void
actisys_timer(void *priv)
{
    actisys_t *dev = (actisys_t *) priv;

    dev->rx_arrived++;

    if (actisys_rx_pending(dev))
        timer_on_auto(&dev->timer, dev->char_period);
}

static void
actisys_receive(void *priv, uint8_t data)
{
    actisys_t *dev = (actisys_t *) priv;

    if ((dev->char_period <= 0.0) || fifo8_is_full(&dev->fifo))
        return;

    fifo8_push(&dev->fifo, data);

    if (!timer_is_enabled(&dev->timer))
        timer_on_auto(&dev->timer, dev->char_period);
}

static size_t
actisys_read(uint8_t *buf, size_t len, void *priv)
{
    actisys_t *dev = (actisys_t *) priv;

    if ((len == 0) || (dev->rx_arrived == 0))
        return 0;

    buf[0] = fifo8_pop(&dev->fifo);
    dev->rx_arrived--;

    return 1;
}

static size_t
actisys_write(uint8_t *buf, size_t len, void *priv)
{
    actisys_t *dev = (actisys_t *) priv;

    if (dev->char_period > 0.0) {
        for (size_t i = 0; i < len; i++)
            irda_broadcast_data(&dev->irda, buf[i]);
    }

    return len;
}

static uint32_t
actisys_status(void *priv)
{
    const actisys_t *dev = (actisys_t *) priv;

    return dev->active ? (CHAR_COM_CTS | CHAR_COM_DSR | CHAR_COM_DCD) : 0;
}

static void
actisys_control(uint32_t flags, void *priv)
{
    actisys_t *dev       = (actisys_t *) priv;
    const int  dtr       = !!(flags & CHAR_COM_DTR);
    const int  rts       = !!(flags & CHAR_COM_RTS);
    const int  num_spd   = dev->is_plus ? 5 : 4;
    const int  was_act   = dev->active;
    double     new_per   = 0.0;

    if (!dtr && !rts) {
        dev->active        = 0;
        dev->pulse_pending = 0;
        dev->speed_idx     = 0;
    } else if (!dtr && rts) {
        /* DTR low, RTS high resets the dongle speed selector to 9600 bps. */
        dev->active        = 0;
        dev->pulse_pending = 0;
        dev->speed_idx     = 0;
    } else if (dtr && !rts) {
        if (was_act)
            dev->pulse_pending = 1;
        dev->active = 0;
    } else {
        if (dev->pulse_pending) {
            dev->speed_idx     = (dev->speed_idx + 1) % num_spd;
            dev->pulse_pending = 0;
        }
        dev->active = 1;
        new_per     = (1000000.0 / (double) actisys_speeds[dev->speed_idx]) * ACTISYS_CHAR_BITS;
    }

    if ((new_per == dev->char_period) && (was_act == dev->active))
        return;

    dev->char_period = new_per;

    if (!dtr && !rts) {
        fifo8_reset(&dev->fifo);
        dev->rx_arrived = 0;
    }

    if (dev->active) {
        actisys_log(dev->log, "active at %i bps\n", actisys_speeds[dev->speed_idx]);
    }

    actisys_restart_timer(dev);
    char_update_status(dev->port);
}

static void
actisys_reset(void *priv)
{
    actisys_t *dev = (actisys_t *) priv;

    fifo8_reset(&dev->fifo);
    dev->rx_arrived = 0;
    timer_stop(&dev->timer);
}

static void
actisys_speed_changed(void *priv)
{
    actisys_restart_timer((actisys_t *) priv);
}

static void *
actisys_init(const device_t *info)
{
    actisys_t *dev = (actisys_t *) calloc(1, sizeof(actisys_t));

    dev->is_plus = (info->local != 0);
    fifo8_create(&dev->fifo, ACTISYS_FIFO_SIZE);
    timer_add(&dev->timer, actisys_timer, dev, 0);

    dev->irda.baud_mask = IRDA_BAUD_9600 | IRDA_BAUD_19200 | IRDA_BAUD_57600 | IRDA_BAUD_115200 |
                          (dev->is_plus ? IRDA_BAUD_38400 : 0u);
    dev->irda.write     = actisys_receive;
    dev->irda.priv      = dev;
    irda_register_device(&dev->irda);

    dev->port = char_attach(0, actisys_read, actisys_write, actisys_status,
                            actisys_control, NULL, dev);
    dev->log  = char_log_open(dev->port, dev->is_plus ? "ACTiSYS IR-220L+" : "ACTiSYS IR-220L");
    actisys_log(dev->log, "init()\n");

    irda_attach_configured_peer();

    return dev;
}

static void
actisys_close(void *priv)
{
    actisys_t *dev = (actisys_t *) priv;

    actisys_log(dev->log, "close()\n");

    timer_stop(&dev->timer);
    irda_unregister_device(&dev->irda);

    log_close(dev->log);
    fifo8_destroy(&dev->fifo);
    free(dev);
}

const device_t actisys_ir220l_device = {
    .name          = "ACTiSYS IR-220L",
    .internal_name = "actisys_ir220l",
    .flags         = DEVICE_COM | DEVICE_HOTPLUG,
    .local         = 0,
    .init          = actisys_init,
    .close         = actisys_close,
    .reset         = actisys_reset,
    .available     = NULL,
    .speed_changed = actisys_speed_changed,
    .force_redraw  = NULL,
    .config        = irda_dongle_config
};

const device_t actisys_ir220l_plus_device = {
    .name          = "ACTiSYS IR-220L+",
    .internal_name = "actisys_ir220l_plus",
    .flags         = DEVICE_COM | DEVICE_HOTPLUG,
    .local         = 1,
    .init          = actisys_init,
    .close         = actisys_close,
    .reset         = actisys_reset,
    .available     = NULL,
    .speed_changed = actisys_speed_changed,
    .force_redraw  = NULL,
    .config        = irda_dongle_config
};

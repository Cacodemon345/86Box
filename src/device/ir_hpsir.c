/*
 * 86Box     A hypervisor and IBM PC system emulator that specializes in
 *           running old operating systems and software designed for IBM
 *           PC systems and compatibles from 1981 through fairly recent
 *           system designs based on the PCI bus.
 *
 *           This file is part of the 86Box distribution.
 *
 *           Generic IrDA SIR (HPSIR) transceiver emulation.
 *
 *           Tracks the UART's own baud rate via port_config so built-in
 *           motherboard IrDA/SIR headers work without dongle signaling.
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

#define HPSIR_FIFO_SIZE 0x10000
#define HPSIR_CHAR_BITS 10.0

typedef struct hpsir_t {
    irda_device_t irda;
    void         *log;
    char_port_t  *port;
    pc_timer_t    timer;

    double   char_period;
    uint32_t rx_arrived;
    Fifo8    fifo;
} hpsir_t;

#ifdef ENABLE_HPSIR_LOG
int hpsir_do_log = ENABLE_HPSIR_LOG;

static void
hpsir_log(void *priv, const char *fmt, ...)
{
    va_list ap;

    if (hpsir_do_log) {
        va_start(ap, fmt);
        log_out(priv, fmt, ap);
        va_end(ap);
    }
}
#else
#    define hpsir_log(priv, fmt, ...)
#endif

static int
hpsir_rx_pending(hpsir_t *dev)
{
    return (dev->char_period > 0.0) && (dev->rx_arrived < fifo8_num_used(&dev->fifo));
}

static void
hpsir_restart_timer(hpsir_t *dev)
{
    timer_stop(&dev->timer);

    if (hpsir_rx_pending(dev))
        timer_on_auto(&dev->timer, dev->char_period);
}

static void
hpsir_timer(void *priv)
{
    hpsir_t *dev = (hpsir_t *) priv;

    dev->rx_arrived++;

    if (hpsir_rx_pending(dev))
        timer_on_auto(&dev->timer, dev->char_period);
}

static void
hpsir_receive(void *priv, uint8_t data)
{
    hpsir_t *dev = (hpsir_t *) priv;

    if ((dev->char_period <= 0.0) || fifo8_is_full(&dev->fifo))
        return;

    fifo8_push(&dev->fifo, data);

    if (!timer_is_enabled(&dev->timer))
        timer_on_auto(&dev->timer, dev->char_period);
}

static size_t
hpsir_read(uint8_t *buf, size_t len, void *priv)
{
    hpsir_t *dev = (hpsir_t *) priv;

    if ((len == 0) || (dev->rx_arrived == 0))
        return 0;

    buf[0] = fifo8_pop(&dev->fifo);
    dev->rx_arrived--;

    return 1;
}

static size_t
hpsir_write(uint8_t *buf, size_t len, void *priv)
{
    hpsir_t *dev = (hpsir_t *) priv;

    if (dev->char_period > 0.0) {
        for (size_t i = 0; i < len; i++)
            irda_broadcast_data(&dev->irda, buf[i]);
    }

    return len;
}

static uint32_t
hpsir_status(void *priv)
{
    const hpsir_t *dev = (hpsir_t *) priv;

    return (dev->char_period > 0.0) ? (CHAR_COM_CTS | CHAR_COM_DSR | CHAR_COM_DCD) : 0;
}

static void
hpsir_port_config(void *priv)
{
    hpsir_t  *dev  = (hpsir_t *) priv;
    uint32_t  baud = (dev->port != NULL) ? dev->port->com.baud : 9600;

    if (baud == 0)
        baud = 9600;
    else if (baud > 115200)
        baud = 115200;

    const double period = (1000000.0 / (double) baud) * HPSIR_CHAR_BITS;
    if (period == dev->char_period)
        return;

    dev->char_period = period;
    hpsir_log(dev->log, "baud = %u bps\n", baud);
    hpsir_restart_timer(dev);
    char_update_status(dev->port);
}

static void
hpsir_reset(void *priv)
{
    hpsir_t *dev = (hpsir_t *) priv;

    fifo8_reset(&dev->fifo);
    dev->rx_arrived = 0;
    timer_stop(&dev->timer);
}

static void
hpsir_speed_changed(void *priv)
{
    hpsir_restart_timer((hpsir_t *) priv);
}

static void *
hpsir_init(UNUSED(const device_t *info))
{
    hpsir_t *dev = (hpsir_t *) calloc(1, sizeof(hpsir_t));

    fifo8_create(&dev->fifo, HPSIR_FIFO_SIZE);
    timer_add(&dev->timer, hpsir_timer, dev, 0);

    dev->irda.baud_mask = IRDA_BAUD_SIR;
    dev->irda.write     = hpsir_receive;
    dev->irda.priv      = dev;
    irda_register_device(&dev->irda);

    dev->port = char_attach(0, hpsir_read, hpsir_write, hpsir_status,
                            NULL, hpsir_port_config, dev);
    dev->log  = char_log_open(dev->port, "Generic HPSIR");
    hpsir_port_config(dev);
    hpsir_log(dev->log, "init()\n");

    irda_attach_configured_peer();

    return dev;
}

static void
hpsir_close(void *priv)
{
    hpsir_t *dev = (hpsir_t *) priv;

    hpsir_log(dev->log, "close()\n");

    timer_stop(&dev->timer);
    irda_unregister_device(&dev->irda);

    log_close(dev->log);
    fifo8_destroy(&dev->fifo);
    free(dev);
}

const device_t hpsir_device = {
    .name          = "Generic IrDA SIR (HPSIR)",
    .internal_name = "irda_hpsir",
    .flags         = DEVICE_COM | DEVICE_HOTPLUG,
    .local         = 0,
    .init          = hpsir_init,
    .close         = hpsir_close,
    .reset         = hpsir_reset,
    .available     = NULL,
    .speed_changed = hpsir_speed_changed,
    .force_redraw  = NULL,
    .config        = irda_dongle_config
};

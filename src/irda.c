/*
 * 86Box     A hypervisor and IBM PC system emulator that specializes in
 *           running old operating systems and software designed for IBM
 *           PC systems and compatibles from 1981 through fairly recent
 *           system designs based on the PCI bus.
 *
 *           This file is part of the 86Box distribution.
 *
 *           IrDA emulation.
 *
 * Authors:  Cacodemon345
 *
 *           Copyright 2024-2026 Cacodemon345.
 */
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <wchar.h>
#define HAVE_STDARG_H
#include <86box/86box.h>
#include <86box/device.h>
#include <86box/log.h>
#include <86box/irda.h>

#define IRDA_MAX_DEVICES 256

#ifdef ENABLE_IRDA_LOG
int irda_do_log = ENABLE_IRDA_LOG;

static void *irda_log_priv;

static void
irda_log(const char *fmt, ...)
{
    va_list ap;

    if (irda_do_log) {
        /* The medium is not a device, so nothing else opens this. */
        if (irda_log_priv == NULL)
            irda_log_priv = log_open("IrDA");

        va_start(ap, fmt);
        log_out(irda_log_priv, fmt, ap);
        va_end(ap);
    }
}
#else
#    define irda_log(fmt, ...)
#endif

const device_config_t irda_dongle_config[] = {
    // clang-format off
    {
        .name           = "peer",
        .description    = "Attached peer",
        .type           = CONFIG_SELECTION,
        .default_string = NULL,
        .default_int    = 1,
        .file_filter    = NULL,
        .spinner        = { 0 },
        .selection      = {
            { .description = "None (shared IrDA medium)", .value = 0 },
            { .description = "IrDA OBEX responder",       .value = 1 },
            { .description = ""                                      }
        },
        .bios           = { { 0 } }
    },
    {
        .name           = "inbox_dir",
        .description    = "OBEX shared/inbox folder",
        .type           = CONFIG_DIRNAME,
        .default_string = "",
        .default_int    = 0,
        .file_filter    = NULL,
        .spinner        = { 0 },
        .selection      = { { 0 } },
        .bios           = { { 0 } }
    },
    { .name = "", .description = "", .type = CONFIG_END }
    // clang-format on
};

static irda_device_t *devices[IRDA_MAX_DEVICES];
static int            irda_count;

void
irda_reset(void)
{
    memset(devices, 0, sizeof(devices));
    irda_count = 0;
}

void
irda_register_device(irda_device_t *irda_device)
{
    if (irda_device == NULL)
        return;

    for (int i = 0; i < irda_count; i++) {
        if (devices[i] == irda_device)
            return;
    }

    if (irda_count >= IRDA_MAX_DEVICES) {
        irda_log("Too many devices\n");
        return;
    }

    devices[irda_count++] = irda_device;
}

void
irda_unregister_device(irda_device_t *irda_device)
{
    if (irda_device == NULL)
        return;

    for (int i = 0; i < irda_count; i++) {
        if (devices[i] == irda_device) {
            irda_count--;
            memmove(&devices[i], &devices[i + 1], (irda_count - i) * sizeof(devices[0]));
            devices[irda_count] = NULL;
            return;
        }
    }
}

void
irda_broadcast_data(irda_device_t *broadcaster, uint8_t data)
{
    irda_device_t *snapshot[IRDA_MAX_DEVICES];
    int            count = irda_count;

    irda_log("Broadcast data: %02X\n", data);

    if (count <= 0)
        return;

    memcpy(snapshot, devices, (size_t) count * sizeof(snapshot[0]));

    for (int i = 0; i < count; i++) {
        irda_device_t *dev = snapshot[i];

        if ((dev == broadcaster) || (dev->write == NULL))
            continue;

        /* Skip devices that were unregistered during an earlier callback. */
        int still_registered = 0;
        for (int j = 0; j < irda_count; j++) {
            if (devices[j] == dev) {
                still_registered = 1;
                break;
            }
        }

        if (still_registered)
            dev->write(dev->priv, data);
    }
}

/* Returns the intersection of baud masks reported by attached transceivers,
   or IRDA_BAUD_9600 if no transceiver declared capabilities or there is no overlap. */
uint32_t
irda_get_baud_mask(const irda_device_t *exclude)
{
    uint32_t mask  = 0;
    int      found = 0;

    for (int i = 0; i < irda_count; i++) {
        const irda_device_t *dev = devices[i];

        if ((dev == exclude) || (dev->baud_mask == 0))
            continue;

        if (!found) {
            mask  = dev->baud_mask;
            found = 1;
        } else {
            mask &= dev->baud_mask;
        }
    }

    return (found && (mask != 0)) ? mask : IRDA_BAUD_9600;
}

void
irda_attach_configured_peer(void)
{
    if (device_get_config_int("peer") == 0)
        return;

    void       *obex  = device_add_inst(&irda_obex_device, device_get_instance());
    const char *inbox = device_get_config_string("inbox_dir");

    if ((obex != NULL) && (inbox != NULL) && (inbox[0] != '\0'))
        irda_obex_set_inbox_dir(obex, inbox);
}

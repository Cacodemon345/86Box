/*
 * 86Box     A hypervisor and IBM PC system emulator that specializes in
 *           running old operating systems and software designed for IBM
 *           PC systems and compatibles from 1981 through fairly recent
 *           system designs based on the PCI bus.
 *
 *           This file is part of the 86Box distribution.
 *
 *           Definitions for the IrDA medium shared by infrared devices.
 *
 * Authors:  Cacodemon345
 *
 *           Copyright 2024-2026 Cacodemon345.
 */
#ifndef EMU_IRDA_H
#define EMU_IRDA_H

#include <stdint.h>

/* IrLAP SIR baud rate capability bits (PI_BAUD_RATE byte 0). */
#define IRDA_BAUD_2400   0x01u
#define IRDA_BAUD_9600   0x02u
#define IRDA_BAUD_19200  0x04u
#define IRDA_BAUD_38400  0x08u
#define IRDA_BAUD_57600  0x10u
#define IRDA_BAUD_115200 0x20u
#define IRDA_BAUD_SIR    0x3fu

/* Function definition. */
typedef void irda_write(void *priv, uint8_t data);

typedef struct irda_device_t {
    uint8_t  pri;       /* Primary or secondary device. */
    uint8_t  conn;      /* Physical number of connection. */
    uint32_t src_addr;  /* Logical address of source station. */
    uint32_t dst_addr;  /* Logical address of destination station. */
    uint32_t baud_mask; /* Supported IrLAP SIR baud bits (0 = unspecified). */

    irda_write *write; /* Write/receive function. */
    void       *priv;  /* Opaque pointer. */
} irda_device_t;

extern const device_t        esi9680_device;
extern const device_t        actisys_ir220l_device;
extern const device_t        actisys_ir220l_plus_device;
extern const device_t        tekram_ir210b_device;
extern const device_t        hpsir_device;
extern const device_t        irda_obex_device;
extern const device_config_t irda_dongle_config[];

extern void     irda_register_device(irda_device_t *irda_device);
extern void     irda_unregister_device(irda_device_t *irda_device);
extern void     irda_broadcast_data(irda_device_t *broadcaster, uint8_t data);
extern uint32_t irda_get_baud_mask(const irda_device_t *exclude);
extern void     irda_attach_configured_peer(void);
extern void     irda_reset(void);

extern void irda_obex_set_inbox_dir(void *priv, const char *dir);

#endif /*EMU_IRDA_H*/

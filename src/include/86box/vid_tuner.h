/*
 * 86Box    A hypervisor and IBM PC system emulator that specializes in
 *          running old operating systems and software designed for IBM
 *          PC systems and compatibles from 1981 through fairly recent
 *          system designs based on the PCI bus.
 *
 *          This file is part of the 86Box distribution.
 *
 *          Definitions for the I2C-controlled PLL TV tuner modules.
 *
 * Authors: Cacodemon345
 *
 *          Copyright 2026 Cacodemon345.
 */
#ifndef EMU_VID_TUNER_H
#define EMU_VID_TUNER_H

/* 7-bit I2C addresses selectable through the AS pin. */
#define TUNER_I2C_ADDR_C0 0x60
#define TUNER_I2C_ADDR_C2 0x61 /* AS pin floating */
#define TUNER_I2C_ADDR_C4 0x62
#define TUNER_I2C_ADDR_C6 0x63

enum {
    TUNER_PHILIPS_FM1236 = 0,      /* NTSC M/N + FM radio */
    TUNER_SAMSUNG_TCPM9091PD27     /* PAL B/G */
};

extern void *tuner_init(void *i2c, uint8_t addr, int model);
extern void  tuner_close(void *priv);

#endif /*EMU_VID_TUNER_H*/

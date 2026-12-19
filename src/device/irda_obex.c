/*
 * 86Box     A hypervisor and IBM PC system emulator that specializes in
 *           running old operating systems and software designed for IBM
 *           PC systems and compatibles from 1981 through fairly recent
 *           system designs based on the PCI bus.
 *
 *           This file is part of the 86Box distribution.
 *
 *           IrDA OBEX secondary station emulation.
 *
 *           Implements:
 *             - IrDA SIR framing (XBOF/BOF/EOF/CE and X.25 CRC-16 FCS)
 *             - IrLAP secondary state machine (XID discovery, SNRM/UA
 *               negotiation, TEST, DISC/DM, I-frame sequencing with
 *               windowed TX/retransmission, RR/RNR/REJ/SREJ)
 *             - IrLMP multiplexer (CONNECT/DISCONNECT/ACCESSMODE)
 *             - LM-IAS information base (Device, OBEX, OBEX:IrXfer)
 *             - TinyTP credit-based flow control and SAR reassembly
 *             - IrOBEX server (CONNECT, PUT, ABORT, DISCONNECT, with
 *               optional safe saving of received files to an inbox folder)
 *
 * Authors:  Cacodemon345
 *
 *           Copyright 2024-2026 Cacodemon345.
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
#include <86box/log.h>
#include <86box/path.h>
#include <86box/plat.h>
#include <86box/irda.h>
#include <86box/random.h>

/* SIR framing. */
#define SIR_XBOF      0xff /* Extra beginning of frame */
#define SIR_BOF       0xc0 /* Beginning of frame */
#define SIR_EOF       0xc1 /* End of frame */
#define SIR_CE        0x7d /* Control escape */
#define SIR_TRANS     0x20 /* Transparency modifier */
#define SIR_XBOFS_NDM 10

#define FCS_INIT 0xffff
#define FCS_GOOD 0xf0b8
#define FCS_POLY 0x8408
#define FCS_SIZE 2

/* IrLAP frames. */
#define IRLAP_CBROADCAST     0xfe /* Broadcast connection address */
#define IRLAP_CMD_FRAME      0x01 /* Command/response bit of the address */
#define IRLAP_PF_BIT         0x10 /* Poll/final bit */
#define IRLAP_XID_FORMAT     0x01
#define IRLAP_BROADCAST      0xffffffff

#define IRLAP_XID_CMD        0x2f
#define IRLAP_XID_RSP        0xaf
#define IRLAP_SNRM_CMD       0x83
#define IRLAP_UA_RSP         0x63
#define IRLAP_DISC_CMD       0x43
#define IRLAP_DM_RSP         0x0f
#define IRLAP_TEST_CMD       0xe3
#define IRLAP_TEST_RSP       0xe3

#define IRLAP_S_MASK         0x0f
#define IRLAP_RR             0x01
#define IRLAP_RNR            0x05
#define IRLAP_REJ            0x09
#define IRLAP_SREJ           0x0d

/* IrLAP negotiation parameters. */
#define IRLAP_PI_BAUD_RATE     0x01
#define IRLAP_PI_LINK_DISC     0x08
#define IRLAP_PI_MAX_TURN_TIME 0x82
#define IRLAP_PI_DATA_SIZE     0x83
#define IRLAP_PI_WINDOW_SIZE   0x84
#define IRLAP_PI_ADD_BOFS      0x85
#define IRLAP_PI_MIN_TURN_TIME 0x86

/* ESI-9680 supports 9600 (0x02), 19200 (0x04), and 115200 (0x20). */
#define IRLAP_SUPPORTED_BAUDS 0x26
#define IRLAP_BAUD_9600_BIT   0x02
#define IRLAP_DEFAULT_DISC    0x02 /* 8 seconds */

#define IRLAP_MAX_FRAME_DATA 2048
#define IRLAP_TX_WINDOW_SIZE 8
#define IRLAP_TX_QUEUE_SIZE  32

/* Discovery information. */
#define HINT_COMPUTER  0x04
#define HINT_EXTENSION 0x80
#define HINT_OBEX      0x20
#define CHARSET_ASCII  0x00

/* IrLMP. */
#define IRLMP_CONTROL_BIT    0x80
#define IRLMP_CONNECT_CMD    0x01
#define IRLMP_CONNECT_CNF    0x81
#define IRLMP_DISCONNECT     0x02
#define IRLMP_ACCESSMODE_CMD 0x03
#define IRLMP_ACCESSMODE_CNF 0x83
#define IRLMP_DISC_NO_LSAP   0x03
#define IRLMP_MAX_CONNS      4

#define LSAP_IAS  0x00
#define LSAP_OBEX 0x04

/* LM-IAS. */
#define IAS_LST_BIT          0x80
#define IAS_OP_MASK          0x3f
#define IAS_GET_VAL_BY_CLASS 0x04
#define IAS_RET_SUCCESS      0x00
#define IAS_RET_NO_CLASS     0x01
#define IAS_RET_NO_ATTR      0x02
#define IAS_RET_UNSUPPORTED  0xff
#define IAS_TYPE_INTEGER     0x01
#define IAS_TYPE_OCTET_SEQ   0x02
#define IAS_TYPE_STRING      0x03

/* TinyTP. */
#define TTP_MORE_BIT     0x80
#define TTP_PARAM_BIT    0x80
#define TTP_CREDIT_MASK  0x7f
#define TTP_INIT_CREDIT  4

/* OBEX. */
#define OBEX_FINAL_BIT           0x80
#define OBEX_VERSION             0x10
#define OBEX_MAX_PACKET_SIZE     4096
#define OBEX_MAX_SDU_SIZE        65536
#define OBEX_MAX_OBJECT_SIZE     (16u * 1024u * 1024u)
#define OBEX_MAX_WHO_LEN         128
#define OBEX_MAX_NAME_LEN        200
#define OBEX_MAX_INBOX_DIR       512

#define OBEX_OP_CONNECT          0x80
#define OBEX_OP_DISCONNECT       0x81
#define OBEX_OP_PUT              0x02
#define OBEX_OP_GET              0x03
#define OBEX_OP_SETPATH          0x85
#define OBEX_OP_ABORT            0xff

#define OBEX_RSP_CONTINUE        0x90
#define OBEX_RSP_SUCCESS         0xa0
#define OBEX_RSP_BAD_REQUEST     0xc0
#define OBEX_RSP_FORBIDDEN       0xc3
#define OBEX_RSP_ENTITY_TOO_LRG  0xce
#define OBEX_RSP_INTERNAL_ERROR  0xd0
#define OBEX_RSP_NOT_IMPLEMENTED 0xd1

#define OBEX_HDR_NAME            0x01
#define OBEX_HDR_BODY            0x48
#define OBEX_HDR_END_OF_BODY     0x49
#define OBEX_HDR_WHO             0x4a
#define OBEX_HDR_LENGTH          0xc3

typedef enum irda_lap_state_t {
    IRLAP_STATE_NDM = 0,
    IRLAP_STATE_NRM
} irda_lap_state_t;

typedef struct irda_tx_frame_t {
    uint16_t len;
    uint8_t  data[IRLAP_MAX_FRAME_DATA];
} irda_tx_frame_t;

typedef struct irlmp_conn_t {
    uint8_t  active;
    uint8_t  dlsap;
    uint8_t  slsap;
    uint8_t  is_ttp;
    uint8_t  tx_credit;
    uint8_t  pending_rx_credit;
    uint8_t  sdu_overflow;
    uint32_t sdu_len;
    uint8_t *sdu_buf;
    uint32_t resp_len;
    uint32_t resp_off;
    uint8_t  resp_buf[OBEX_MAX_WHO_LEN + 32];
} irlmp_conn_t;

typedef struct irda_obex_t {
    irda_device_t irda;
    void         *log;

    /* SIR RX framing state. */
    uint32_t data_count;
    uint8_t  data[0x10000];
    uint8_t  in_frame;
    uint8_t  complement_next;

    /* IrLAP state. */
    irda_lap_state_t lap_state;
    uint8_t          connection_address;
    uint32_t         address;
    uint32_t         address_dest;
    uint32_t         peer_baud;
    uint16_t         peer_data_size;
    uint8_t          peer_window_size;
    uint8_t          tx_xbofs;
    uint8_t          vr;
    uint8_t          vs;
    uint8_t          va;
    uint8_t          tx_next;
    uint8_t          need_rej;

    irda_tx_frame_t unacked[IRLAP_TX_WINDOW_SIZE];
    irda_tx_frame_t tx_queue[IRLAP_TX_QUEUE_SIZE];
    uint8_t         tx_q_head;
    uint8_t         tx_q_tail;
    uint8_t         tx_q_count;

    /* IrLMP / TinyTP connections. */
    irlmp_conn_t conns[IRLMP_MAX_CONNS];

    /* OBEX session state. */
    uint8_t  obex_connected;
    uint8_t  obex_conn_slsap;
    uint16_t obex_peer_max_pkt;
    uint8_t  put_active;
    uint8_t  put_saw_body;
    uint8_t  put_saw_eob;
    uint32_t put_expected_len;
    uint32_t put_len;
    uint32_t put_cap;
    uint8_t *put_buf;
    char     put_name[OBEX_MAX_NAME_LEN + 1];

    char     inbox_dir[OBEX_MAX_INBOX_DIR];
    uint32_t received_count;
    uint32_t last_rx_len;
    char     last_rx_name[OBEX_MAX_NAME_LEN + 1];
} irda_obex_t;

#ifdef ENABLE_IRDA_OBEX_LOG
int irda_obex_do_log = ENABLE_IRDA_OBEX_LOG;

static void
irda_obex_log(void *priv, const char *fmt, ...)
{
    va_list ap;

    if (irda_obex_do_log) {
        va_start(ap, fmt);
        log_out(priv, fmt, ap);
        va_end(ap);
    }
}
#else
#    define irda_obex_log(priv, fmt, ...)
#endif

static uint16_t
get_be16(const uint8_t *p)
{
    return (uint16_t) (((uint16_t) p[0] << 8) | p[1]);
}

static void
put_be16(uint8_t *p, uint16_t v)
{
    p[0] = (uint8_t) (v >> 8);
    p[1] = (uint8_t) (v & 0xff);
}

static uint32_t
get_be32(const uint8_t *p)
{
    return ((uint32_t) p[0] << 24) | ((uint32_t) p[1] << 16) |
           ((uint32_t) p[2] << 8) | (uint32_t) p[3];
}

static void
put_be32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t) (v >> 24);
    p[1] = (uint8_t) (v >> 16);
    p[2] = (uint8_t) (v >> 8);
    p[3] = (uint8_t) (v & 0xff);
}

static uint32_t
get_le32(const uint8_t *p)
{
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) |
           ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

static void
put_le32(uint8_t *p, uint32_t v)
{
    p[0] = (uint8_t) (v & 0xff);
    p[1] = (uint8_t) ((v >> 8) & 0xff);
    p[2] = (uint8_t) ((v >> 16) & 0xff);
    p[3] = (uint8_t) ((v >> 24) & 0xff);
}

static uint8_t
highest_bit_mask(uint8_t val)
{
    for (int i = 7; i >= 0; i--) {
        if (val & (uint8_t) (1u << i))
            return (uint8_t) (1u << i);
    }

    return 0;
}

static uint32_t
baud_from_bit(uint8_t bit)
{
    static const uint32_t bauds[8] = {
        2400, 9600, 19200, 38400, 57600, 115200, 576000, 1152000
    };

    for (int i = 0; i < 8; i++) {
        if (bit & (uint8_t) (1u << i))
            return bauds[i];
    }

    return 9600;
}

static uint16_t
data_size_from_bits(uint8_t bits)
{
    static const uint16_t sizes[6] = { 64, 128, 256, 512, 1024, 2048 };

    for (int i = 5; i >= 0; i--) {
        if (bits & (uint8_t) (1u << i))
            return sizes[i];
    }

    return 64;
}

static uint8_t
window_size_from_bits(uint8_t bits)
{
    for (int i = 6; i >= 0; i--) {
        if (bits & (uint8_t) (1u << i))
            return (uint8_t) (i + 1);
    }

    return 1;
}

static uint8_t
xbofs_from_bits(uint8_t bits, uint32_t baud)
{
    static const uint8_t bofs[8] = { 48, 24, 12, 5, 3, 2, 1, 0 };
    uint32_t             raw     = 48;

    for (int i = 7; i >= 0; i--) {
        if (bits & (uint8_t) (1u << i)) {
            raw = bofs[i];
            break;
        }
    }

    if ((baud > 0) && (baud < 115200)) {
        const uint32_t div = 115200u / baud;
        raw                = (raw + div - 1u) / div;
    }

    return (uint8_t) raw;
}

/* ------------------------------------------------------------------------ */
/* SIR framing                                                              */
/* ------------------------------------------------------------------------ */

static uint16_t
irda_obex_fcs(uint16_t fcs, uint8_t data)
{
    fcs ^= data;

    for (uint8_t i = 0; i < 8; i++)
        fcs = (fcs & 1) ? ((fcs >> 1) ^ FCS_POLY) : (fcs >> 1);

    return fcs;
}

static void
irda_obex_send_byte(irda_obex_t *irda_obex, uint8_t data)
{
    if ((data == SIR_BOF) || (data == SIR_EOF) || (data == SIR_CE)) {
        irda_broadcast_data(&irda_obex->irda, SIR_CE);
        data ^= SIR_TRANS;
    }

    irda_broadcast_data(&irda_obex->irda, data);
}

static void
irda_obex_send_frame_xbofs(irda_obex_t *irda_obex, const uint8_t *frame, uint32_t len, uint8_t xbofs)
{
    uint16_t fcs = FCS_INIT;

    for (uint8_t i = 0; i < xbofs; i++)
        irda_broadcast_data(&irda_obex->irda, SIR_XBOF);

    irda_broadcast_data(&irda_obex->irda, SIR_BOF);

    for (uint32_t i = 0; i < len; i++) {
        fcs = irda_obex_fcs(fcs, frame[i]);
        irda_obex_send_byte(irda_obex, frame[i]);
    }

    /* The FCS is sent complemented, low byte first. */
    fcs = (uint16_t) (~fcs);
    irda_obex_send_byte(irda_obex, (uint8_t) (fcs & 0xff));
    irda_obex_send_byte(irda_obex, (uint8_t) (fcs >> 8));

    irda_broadcast_data(&irda_obex->irda, SIR_EOF);
}

static void
irda_obex_send_frame(irda_obex_t *irda_obex, const uint8_t *frame, uint32_t len)
{
    irda_obex_send_frame_xbofs(irda_obex, frame, len, irda_obex->tx_xbofs);
}

/* ------------------------------------------------------------------------ */
/* OBEX server                                                              */
/* ------------------------------------------------------------------------ */

static void
obex_abort_put(irda_obex_t *irda_obex)
{
    free(irda_obex->put_buf);
    irda_obex->put_buf          = NULL;
    irda_obex->put_len          = 0;
    irda_obex->put_cap          = 0;
    irda_obex->put_expected_len = 0;
    irda_obex->put_active       = 0;
    irda_obex->put_saw_body     = 0;
    irda_obex->put_saw_eob      = 0;
    irda_obex->put_name[0]      = '\0';
}

static void
obex_reset_session(irda_obex_t *irda_obex)
{
    obex_abort_put(irda_obex);
    irda_obex->obex_connected    = 0;
    irda_obex->obex_conn_slsap   = 0;
    irda_obex->obex_peer_max_pkt = OBEX_MAX_PACKET_SIZE;
}

static void
obex_sanitize_name(char *dst, size_t dst_size, const char *src)
{
    const char *base = src;
    size_t      out  = 0;

    if (dst_size == 0)
        return;

    /* Strip any Unix or Windows directory prefix. */
    for (const char *p = src; *p != '\0'; p++) {
        if ((*p == '/') || (*p == '\\'))
            base = p + 1;
    }

    for (const char *p = base; (*p != '\0') && (out < (dst_size - 1)); p++) {
        unsigned char ch = (unsigned char) *p;

        if ((ch < 0x20) || (ch == 0x7f) || (ch == '<') || (ch == '>') ||
            (ch == ':') || (ch == '"') || (ch == '/') || (ch == '\\') ||
            (ch == '|') || (ch == '?') || (ch == '*'))
            dst[out++] = '_';
        else
            dst[out++] = (char) ch;
    }

    dst[out] = '\0';

    if ((out == 0) || !strcmp(dst, ".") || !strcmp(dst, ".."))
        snprintf(dst, dst_size, "%s", "received_object");
    else if (dst[0] == '.')
        dst[0] = '_';
}

static void
obex_decode_name_utf16be(char *dst, size_t dst_size, const uint8_t *src, uint32_t len)
{
    char   raw[OBEX_MAX_NAME_LEN * 2 + 4];
    size_t out = 0;

    for (uint32_t i = 0; (i + 1) < len; i += 2) {
        const uint16_t cp = get_be16(src + i);

        if (cp == 0)
            break;

        /* Skip UTF-16 surrogate halves safely. */
        if ((cp >= 0xd800) && (cp <= 0xdfff))
            continue;

        if (cp < 0x80) {
            if ((out + 1) >= sizeof(raw))
                break;
            raw[out++] = (char) cp;
        } else if (cp < 0x800) {
            if ((out + 2) >= sizeof(raw))
                break;
            raw[out++] = (char) (0xc0 | (cp >> 6));
            raw[out++] = (char) (0x80 | (cp & 0x3f));
        } else {
            if ((out + 3) >= sizeof(raw))
                break;
            raw[out++] = (char) (0xe0 | (cp >> 12));
            raw[out++] = (char) (0x80 | ((cp >> 6) & 0x3f));
            raw[out++] = (char) (0x80 | (cp & 0x3f));
        }
    }

    raw[out] = '\0';
    obex_sanitize_name(dst, dst_size, raw);
}

static int
obex_append_body(irda_obex_t *irda_obex, const uint8_t *data, uint32_t len)
{
    if (len == 0)
        return 0;

    if ((irda_obex->put_len > OBEX_MAX_OBJECT_SIZE) ||
        (len > (OBEX_MAX_OBJECT_SIZE - irda_obex->put_len)))
        return -2; /* Too large. */

    const uint32_t needed = irda_obex->put_len + len;
    if (needed > irda_obex->put_cap) {
        uint32_t new_cap = (irda_obex->put_cap == 0) ? 1024u : irda_obex->put_cap;

        while (new_cap < needed) {
            if (new_cap >= (OBEX_MAX_OBJECT_SIZE / 2u)) {
                new_cap = OBEX_MAX_OBJECT_SIZE;
                break;
            }
            new_cap *= 2u;
        }

        uint8_t *grown = (uint8_t *) realloc(irda_obex->put_buf, new_cap);
        if (grown == NULL)
            return -1;

        irda_obex->put_buf = grown;
        irda_obex->put_cap = new_cap;
    }

    memcpy(irda_obex->put_buf + irda_obex->put_len, data, len);
    irda_obex->put_len = needed;
    return 0;
}

static int
obex_save_to_inbox(irda_obex_t *irda_obex, const char *name)
{
    char        candidate[OBEX_MAX_INBOX_DIR + OBEX_MAX_NAME_LEN + 32];
    char        alt_name[OBEX_MAX_NAME_LEN + 32];
    const char *dot;
    size_t      stem_len;
    FILE       *fp;

    if (irda_obex->inbox_dir[0] == '\0')
        return 0;

    dot      = strrchr(name, '.');
    stem_len = (dot != NULL) ? (size_t) (dot - name) : strlen(name);

    for (int attempt = 0; attempt < 10000; attempt++) {
        if (attempt == 0) {
            snprintf(alt_name, sizeof(alt_name), "%s", name);
        } else if (dot != NULL) {
            snprintf(alt_name, sizeof(alt_name), "%.*s_%d%s", (int) stem_len, name, attempt, dot);
        } else {
            snprintf(alt_name, sizeof(alt_name), "%s_%d", name, attempt);
        }

        path_append_filename(candidate, irda_obex->inbox_dir, alt_name);

        fp = plat_fopen(candidate, "rb");
        if (fp != NULL) {
            fclose(fp);
            continue;
        }

        fp = plat_fopen(candidate, "wb");
        if (fp == NULL)
            return -1;

        if ((irda_obex->put_len > 0) &&
            (fwrite(irda_obex->put_buf, 1, irda_obex->put_len, fp) != irda_obex->put_len)) {
            fclose(fp);
            remove(candidate);
            return -1;
        }

        if (fclose(fp) != 0) {
            remove(candidate);
            return -1;
        }

        irda_obex_log(irda_obex->log, "Saved OBEX object (%u bytes) to %s\n",
                      irda_obex->put_len, candidate);
        return 0;
    }

    return -1;
}

static void
obex_queue_simple_rsp(irlmp_conn_t *conn, uint8_t code)
{
    conn->resp_buf[0] = code;
    put_be16(&conn->resp_buf[1], 3);
    conn->resp_len = 3;
    conn->resp_off = 0;
}

static void
obex_handle_connect(irda_obex_t *irda_obex, irlmp_conn_t *conn, const uint8_t *pkt, uint32_t pkt_len)
{
    uint8_t  who[OBEX_MAX_WHO_LEN];
    uint16_t who_len = 0;
    uint32_t pos     = 7;

    if (pkt_len < 7) {
        obex_queue_simple_rsp(conn, OBEX_RSP_BAD_REQUEST);
        return;
    }

    uint16_t peer_max = get_be16(pkt + 5);
    if (peer_max < 255)
        peer_max = 255;

    while (pos < pkt_len) {
        const uint8_t hid = pkt[pos];
        const uint8_t enc = hid & 0xc0;
        uint32_t      hlen;

        if ((enc == 0x00) || (enc == 0x40)) {
            if ((pos + 3) > pkt_len) {
                obex_queue_simple_rsp(conn, OBEX_RSP_BAD_REQUEST);
                return;
            }
            hlen = get_be16(pkt + pos + 1);
            if ((hlen < 3) || ((pos + hlen) > pkt_len)) {
                obex_queue_simple_rsp(conn, OBEX_RSP_BAD_REQUEST);
                return;
            }
            if (hid == OBEX_HDR_WHO) {
                const uint32_t vlen = hlen - 3;
                if (vlen <= OBEX_MAX_WHO_LEN) {
                    who_len = (uint16_t) vlen;
                    if (who_len > 0)
                        memcpy(who, pkt + pos + 3, who_len);
                }
            }
        } else if (enc == 0x80) {
            if ((pos + 2) > pkt_len) {
                obex_queue_simple_rsp(conn, OBEX_RSP_BAD_REQUEST);
                return;
            }
            hlen = 2;
        } else {
            if ((pos + 5) > pkt_len) {
                obex_queue_simple_rsp(conn, OBEX_RSP_BAD_REQUEST);
                return;
            }
            hlen = 5;
        }

        pos += hlen;
    }

    obex_abort_put(irda_obex);
    irda_obex->obex_connected    = 1;
    irda_obex->obex_conn_slsap   = conn->slsap;
    irda_obex->obex_peer_max_pkt = peer_max;

    uint16_t rsp_len  = 7;
    conn->resp_buf[0] = OBEX_RSP_SUCCESS;
    conn->resp_buf[3] = OBEX_VERSION;
    conn->resp_buf[4] = 0x00;
    put_be16(&conn->resp_buf[5], OBEX_MAX_PACKET_SIZE);

    if (who_len > 0) {
        conn->resp_buf[7] = OBEX_HDR_WHO;
        put_be16(&conn->resp_buf[8], (uint16_t) (who_len + 3));
        memcpy(&conn->resp_buf[10], who, who_len);
        rsp_len = (uint16_t) (10 + who_len);
    }

    put_be16(&conn->resp_buf[1], rsp_len);
    conn->resp_len = rsp_len;
    conn->resp_off = 0;

    irda_obex_log(irda_obex->log, "OBEX CONNECT accepted (peer max pkt %u)\n", peer_max);
}

static void
obex_handle_put(irda_obex_t *irda_obex, irlmp_conn_t *conn, const uint8_t *pkt, uint32_t pkt_len, int final)
{
    uint32_t pos = 3;

    if (!irda_obex->obex_connected || (irda_obex->obex_conn_slsap != conn->slsap)) {
        obex_queue_simple_rsp(conn, OBEX_RSP_BAD_REQUEST);
        return;
    }

    if (!irda_obex->put_active) {
        obex_abort_put(irda_obex);
        irda_obex->put_active = 1;
    }

    while (pos < pkt_len) {
        const uint8_t hid = pkt[pos];
        const uint8_t enc = hid & 0xc0;
        uint32_t      hlen;

        if ((enc == 0x00) || (enc == 0x40)) {
            if ((pos + 3) > pkt_len) {
                obex_abort_put(irda_obex);
                obex_queue_simple_rsp(conn, OBEX_RSP_BAD_REQUEST);
                return;
            }
            hlen = get_be16(pkt + pos + 1);
            if ((hlen < 3) || ((pos + hlen) > pkt_len)) {
                obex_abort_put(irda_obex);
                obex_queue_simple_rsp(conn, OBEX_RSP_BAD_REQUEST);
                return;
            }

            const uint8_t *val  = pkt + pos + 3;
            const uint32_t vlen = hlen - 3;

            if (hid == OBEX_HDR_NAME) {
                obex_decode_name_utf16be(irda_obex->put_name, sizeof(irda_obex->put_name), val, vlen);
            } else if ((hid == OBEX_HDR_BODY) || (hid == OBEX_HDR_END_OF_BODY)) {
                const int rc = obex_append_body(irda_obex, val, vlen);
                if (rc == -2) {
                    obex_abort_put(irda_obex);
                    obex_queue_simple_rsp(conn, OBEX_RSP_ENTITY_TOO_LRG);
                    return;
                }
                if (rc < 0) {
                    obex_abort_put(irda_obex);
                    obex_queue_simple_rsp(conn, OBEX_RSP_INTERNAL_ERROR);
                    return;
                }
                if (hid == OBEX_HDR_BODY)
                    irda_obex->put_saw_body = 1;
                else
                    irda_obex->put_saw_eob = 1;
            }
        } else if (enc == 0x80) {
            if ((pos + 2) > pkt_len) {
                obex_abort_put(irda_obex);
                obex_queue_simple_rsp(conn, OBEX_RSP_BAD_REQUEST);
                return;
            }
            hlen = 2;
        } else {
            if ((pos + 5) > pkt_len) {
                obex_abort_put(irda_obex);
                obex_queue_simple_rsp(conn, OBEX_RSP_BAD_REQUEST);
                return;
            }
            hlen = 5;
            if (hid == OBEX_HDR_LENGTH)
                irda_obex->put_expected_len = get_be32(pkt + pos + 1);
        }

        pos += hlen;
    }

    if (!final) {
        obex_queue_simple_rsp(conn, OBEX_RSP_CONTINUE);
        return;
    }

    if (!irda_obex->put_saw_body && !irda_obex->put_saw_eob) {
        /* Empty PUT without Body/End-of-Body is an OBEX DELETE request. */
        obex_abort_put(irda_obex);
        obex_queue_simple_rsp(conn, OBEX_RSP_FORBIDDEN);
        return;
    }

    const char *final_name = (irda_obex->put_name[0] != '\0') ? irda_obex->put_name : "received_object";
    if (obex_save_to_inbox(irda_obex, final_name) < 0) {
        obex_abort_put(irda_obex);
        obex_queue_simple_rsp(conn, OBEX_RSP_INTERNAL_ERROR);
        return;
    }

    irda_obex->received_count++;
    irda_obex->last_rx_len = irda_obex->put_len;
    snprintf(irda_obex->last_rx_name, sizeof(irda_obex->last_rx_name), "%s", final_name);

    irda_obex_log(irda_obex->log, "OBEX PUT complete: %s (%u bytes)\n",
                  irda_obex->last_rx_name, irda_obex->last_rx_len);

    obex_abort_put(irda_obex);
    obex_queue_simple_rsp(conn, OBEX_RSP_SUCCESS);
}

static void
obex_receive(irda_obex_t *irda_obex, irlmp_conn_t *conn, const uint8_t *pkt, uint32_t len)
{
    if (len < 3) {
        obex_queue_simple_rsp(conn, OBEX_RSP_BAD_REQUEST);
        return;
    }

    const uint8_t  opcode  = pkt[0];
    const uint16_t pkt_len = get_be16(pkt + 1);

    if ((pkt_len < 3) || (pkt_len > len)) {
        obex_queue_simple_rsp(conn, OBEX_RSP_BAD_REQUEST);
        return;
    }

    switch (opcode) {
        case OBEX_OP_CONNECT:
            obex_handle_connect(irda_obex, conn, pkt, pkt_len);
            break;

        case OBEX_OP_DISCONNECT:
            if (!irda_obex->obex_connected || (irda_obex->obex_conn_slsap != conn->slsap)) {
                obex_queue_simple_rsp(conn, OBEX_RSP_BAD_REQUEST);
                break;
            }
            obex_reset_session(irda_obex);
            obex_queue_simple_rsp(conn, OBEX_RSP_SUCCESS);
            irda_obex_log(irda_obex->log, "OBEX DISCONNECT\n");
            break;

        case OBEX_OP_PUT:
        case OBEX_OP_PUT | OBEX_FINAL_BIT:
            obex_handle_put(irda_obex, conn, pkt, pkt_len, !!(opcode & OBEX_FINAL_BIT));
            break;

        case OBEX_OP_ABORT:
            obex_abort_put(irda_obex);
            obex_queue_simple_rsp(conn, OBEX_RSP_SUCCESS);
            irda_obex_log(irda_obex->log, "OBEX ABORT\n");
            break;

        case OBEX_OP_GET:
        case OBEX_OP_GET | OBEX_FINAL_BIT:
        case OBEX_OP_SETPATH:
        default:
            obex_queue_simple_rsp(conn, OBEX_RSP_NOT_IMPLEMENTED);
            break;
    }
}

/* ------------------------------------------------------------------------ */
/* IrLAP TX window & queue                                                  */
/* ------------------------------------------------------------------------ */

static int
irlap_queue_iframe(irda_obex_t *irda_obex, const uint8_t *data, uint32_t len)
{
    if ((len > IRLAP_MAX_FRAME_DATA) || (irda_obex->tx_q_count >= IRLAP_TX_QUEUE_SIZE))
        return -1;

    irda_tx_frame_t *slot = &irda_obex->tx_queue[irda_obex->tx_q_tail];
    slot->len             = (uint16_t) len;
    if (len > 0)
        memcpy(slot->data, data, len);

    irda_obex->tx_q_tail = (uint8_t) ((irda_obex->tx_q_tail + 1u) % IRLAP_TX_QUEUE_SIZE);
    irda_obex->tx_q_count++;
    return 0;
}

static int
irlap_ack_tx(irda_obex_t *irda_obex, uint8_t nr)
{
    const uint8_t in_flight = (uint8_t) ((irda_obex->vs - irda_obex->va) & 7u);
    const uint8_t acked     = (uint8_t) ((nr - irda_obex->va) & 7u);

    if (acked > in_flight)
        return 0;

    const uint8_t sent_ahead = (uint8_t) ((irda_obex->tx_next - irda_obex->va) & 7u);
    if (sent_ahead < acked)
        irda_obex->tx_next = nr;

    irda_obex->va = nr;
    return 1;
}

static int
irlap_has_pending_tx(const irda_obex_t *irda_obex)
{
    const uint8_t in_flight = (uint8_t) ((irda_obex->vs - irda_obex->va) & 7u);

    return (irda_obex->tx_next != irda_obex->vs) ||
           ((in_flight < (IRLAP_TX_WINDOW_SIZE - 1u)) && (irda_obex->tx_q_count > 0));
}

static void
irlap_send_unacked_iframe(irda_obex_t *irda_obex, uint8_t ns, int final)
{
    const irda_tx_frame_t *slot = &irda_obex->unacked[ns];
    uint8_t                frame[2 + IRLAP_MAX_FRAME_DATA];

    frame[0] = irda_obex->connection_address;
    frame[1] = (uint8_t) ((irda_obex->vr << 5) | (final ? IRLAP_PF_BIT : 0) | (ns << 1));
    if (slot->len > 0)
        memcpy(&frame[2], slot->data, slot->len);

    irda_obex_send_frame(irda_obex, frame, 2u + slot->len);
}

static void
irlap_send_s_frame(irda_obex_t *irda_obex, uint8_t code)
{
    uint8_t frame[2];

    frame[0] = irda_obex->connection_address;
    frame[1] = (uint8_t) ((irda_obex->vr << 5) | IRLAP_PF_BIT | code);
    irda_obex_send_frame(irda_obex, frame, sizeof(frame));
}

static uint8_t
irlap_flush_tx(irda_obex_t *irda_obex)
{
    uint8_t sent = 0;

    while ((sent < irda_obex->peer_window_size) && irlap_has_pending_tx(irda_obex)) {
        if (irda_obex->tx_next == irda_obex->vs) {
            irda_tx_frame_t *src = &irda_obex->tx_queue[irda_obex->tx_q_head];
            irda_obex->unacked[irda_obex->vs] = *src;
            irda_obex->tx_q_head              = (uint8_t) ((irda_obex->tx_q_head + 1u) % IRLAP_TX_QUEUE_SIZE);
            irda_obex->tx_q_count--;
            irda_obex->vs = (uint8_t) ((irda_obex->vs + 1u) & 7u);
        }

        const uint8_t ns      = irda_obex->tx_next;
        irda_obex->tx_next    = (uint8_t) ((irda_obex->tx_next + 1u) & 7u);
        const int is_last     = ((uint8_t) (sent + 1u) >= irda_obex->peer_window_size) ||
                                !irlap_has_pending_tx(irda_obex);

        irlap_send_unacked_iframe(irda_obex, ns, is_last);
        sent++;
    }

    return sent;
}

/* ------------------------------------------------------------------------ */
/* TinyTP & IrLMP                                                           */
/* ------------------------------------------------------------------------ */

static void
irlmp_free_conn(irda_obex_t *irda_obex, irlmp_conn_t *conn)
{
    if (conn->is_ttp && irda_obex->obex_connected && (irda_obex->obex_conn_slsap == conn->slsap))
        obex_reset_session(irda_obex);

    free(conn->sdu_buf);
    memset(conn, 0, sizeof(*conn));
}

static void
irlmp_reset_conns(irda_obex_t *irda_obex)
{
    for (int i = 0; i < IRLMP_MAX_CONNS; i++)
        irlmp_free_conn(irda_obex, &irda_obex->conns[i]);
}

static irlmp_conn_t *
irlmp_find_conn(irda_obex_t *irda_obex, uint8_t dlsap, uint8_t slsap)
{
    for (int i = 0; i < IRLMP_MAX_CONNS; i++) {
        if (irda_obex->conns[i].active &&
            (irda_obex->conns[i].dlsap == dlsap) &&
            (irda_obex->conns[i].slsap == slsap))
            return &irda_obex->conns[i];
    }

    return NULL;
}

static irlmp_conn_t *
irlmp_alloc_conn(irda_obex_t *irda_obex, uint8_t dlsap, uint8_t slsap)
{
    irlmp_conn_t *existing = irlmp_find_conn(irda_obex, dlsap, slsap);
    if (existing != NULL) {
        irlmp_free_conn(irda_obex, existing);
        existing->active = 1;
        existing->dlsap  = dlsap;
        existing->slsap  = slsap;
        return existing;
    }

    for (int i = 0; i < IRLMP_MAX_CONNS; i++) {
        if (!irda_obex->conns[i].active) {
            irda_obex->conns[i].active = 1;
            irda_obex->conns[i].dlsap  = dlsap;
            irda_obex->conns[i].slsap  = slsap;
            return &irda_obex->conns[i];
        }
    }

    return NULL;
}

static void
irlmp_send_ctrl(irda_obex_t *irda_obex, uint8_t peer_slsap, uint8_t our_dlsap,
                uint8_t opcode, uint8_t arg, const uint8_t *extra, uint32_t extra_len)
{
    uint8_t buf[64];

    if ((4u + extra_len) > sizeof(buf))
        return;

    buf[0] = (uint8_t) (IRLMP_CONTROL_BIT | (peer_slsap & 0x7fu));
    buf[1] = (uint8_t) (our_dlsap & 0x7fu);
    buf[2] = opcode;
    buf[3] = arg;
    if (extra_len > 0)
        memcpy(&buf[4], extra, extra_len);

    irlap_queue_iframe(irda_obex, buf, 4u + extra_len);
}

static void
ttp_pump_data(irda_obex_t *irda_obex, irlmp_conn_t *conn)
{
    uint32_t max_payload = (irda_obex->peer_data_size > 5) ? (uint32_t) (irda_obex->peer_data_size - 5u) : 16u;
    uint8_t  pkt[IRLAP_MAX_FRAME_DATA];

    if (max_payload > (IRLAP_MAX_FRAME_DATA - 3u))
        max_payload = IRLAP_MAX_FRAME_DATA - 3u;

    while ((conn->resp_off < conn->resp_len) && (conn->tx_credit > 0) &&
           (irda_obex->tx_q_count < IRLAP_TX_QUEUE_SIZE)) {
        uint32_t       rem    = conn->resp_len - conn->resp_off;
        const uint32_t chunk  = (rem > max_payload) ? max_payload : rem;
        const int      more   = (chunk < rem);
        uint8_t        credit = conn->pending_rx_credit;

        if (credit > TTP_CREDIT_MASK)
            credit = TTP_CREDIT_MASK;

        pkt[0] = conn->slsap;
        pkt[1] = conn->dlsap;
        pkt[2] = (uint8_t) ((more ? TTP_MORE_BIT : 0) | credit);
        memcpy(&pkt[3], conn->resp_buf + conn->resp_off, chunk);

        if (irlap_queue_iframe(irda_obex, pkt, 3u + chunk) < 0)
            break;

        conn->pending_rx_credit = (uint8_t) (conn->pending_rx_credit - credit);
        conn->tx_credit--;
        conn->resp_off += chunk;
    }

    if (conn->resp_off >= conn->resp_len) {
        conn->resp_len = 0;
        conn->resp_off = 0;
    }
}

static void
ttp_pump_tx(irda_obex_t *irda_obex, irlmp_conn_t *conn)
{
    uint8_t pkt[3];

    ttp_pump_data(irda_obex, conn);

    /* Dataless credit-only frames do not consume peer transmit credit. */
    if ((conn->pending_rx_credit > 0) && (irda_obex->tx_q_count < IRLAP_TX_QUEUE_SIZE)) {
        uint8_t credit = conn->pending_rx_credit;
        if (credit > TTP_CREDIT_MASK)
            credit = TTP_CREDIT_MASK;

        pkt[0] = conn->slsap;
        pkt[1] = conn->dlsap;
        pkt[2] = credit;

        if (irlap_queue_iframe(irda_obex, pkt, sizeof(pkt)) == 0)
            conn->pending_rx_credit = (uint8_t) (conn->pending_rx_credit - credit);
    }
}

static void
ttp_pump_all(irda_obex_t *irda_obex)
{
    for (int i = 0; i < IRLMP_MAX_CONNS; i++) {
        if (irda_obex->conns[i].active && irda_obex->conns[i].is_ttp)
            ttp_pump_tx(irda_obex, &irda_obex->conns[i]);
    }
}

static void
ttp_receive_data(irda_obex_t *irda_obex, irlmp_conn_t *conn, const uint8_t *data, uint32_t len)
{
    if (len < 1)
        return;

    const uint8_t more         = !!(data[0] & TTP_MORE_BIT);
    const uint8_t delta_credit = data[0] & TTP_CREDIT_MASK;
    const uint32_t new_credit  = (uint32_t) conn->tx_credit + delta_credit;

    conn->tx_credit = (new_credit > 127u) ? 127u : (uint8_t) new_credit;

    if (len == 1)
        return; /* Credit-only frame. */

    const uint8_t *payload = data + 1;
    const uint32_t plen    = len - 1;

    if (conn->pending_rx_credit < TTP_CREDIT_MASK)
        conn->pending_rx_credit++;

    if (!conn->sdu_overflow) {
        if ((conn->sdu_len > OBEX_MAX_SDU_SIZE) || (plen > (OBEX_MAX_SDU_SIZE - conn->sdu_len))) {
            conn->sdu_overflow = 1;
            conn->sdu_len      = 0;
        } else {
            if (conn->sdu_buf == NULL) {
                conn->sdu_buf = (uint8_t *) malloc(OBEX_MAX_SDU_SIZE);
                if (conn->sdu_buf == NULL)
                    conn->sdu_overflow = 1;
            }
            if (!conn->sdu_overflow) {
                memcpy(conn->sdu_buf + conn->sdu_len, payload, plen);
                conn->sdu_len += plen;
            }
        }
    }

    if (more)
        return;

    if (conn->sdu_overflow) {
        conn->sdu_overflow = 0;
        conn->sdu_len      = 0;
        obex_queue_simple_rsp(conn, OBEX_RSP_BAD_REQUEST);
    } else {
        obex_receive(irda_obex, conn, conn->sdu_buf, conn->sdu_len);
        conn->sdu_len = 0;
    }

    ttp_pump_data(irda_obex, conn);
}

/* ------------------------------------------------------------------------ */
/* LM-IAS                                                                   */
/* ------------------------------------------------------------------------ */

static void
ias_send_gvc_int(irda_obex_t *irda_obex, irlmp_conn_t *conn, uint16_t obj_id, uint32_t value)
{
    uint8_t pkt[16];

    pkt[0] = conn->slsap;
    pkt[1] = conn->dlsap;
    pkt[2] = IAS_LST_BIT | IAS_GET_VAL_BY_CLASS;
    pkt[3] = IAS_RET_SUCCESS;
    put_be16(&pkt[4], 1);
    put_be16(&pkt[6], obj_id);
    pkt[8] = IAS_TYPE_INTEGER;
    put_be32(&pkt[9], value);

    irlap_queue_iframe(irda_obex, pkt, 13);
}

static void
ias_send_gvc_octseq(irda_obex_t *irda_obex, irlmp_conn_t *conn, uint16_t obj_id,
                    const uint8_t *octs, uint16_t oct_len)
{
    uint8_t pkt[64];

    if ((11u + oct_len) > sizeof(pkt))
        return;

    pkt[0] = conn->slsap;
    pkt[1] = conn->dlsap;
    pkt[2] = IAS_LST_BIT | IAS_GET_VAL_BY_CLASS;
    pkt[3] = IAS_RET_SUCCESS;
    put_be16(&pkt[4], 1);
    put_be16(&pkt[6], obj_id);
    pkt[8] = IAS_TYPE_OCTET_SEQ;
    put_be16(&pkt[9], oct_len);
    memcpy(&pkt[11], octs, oct_len);

    irlap_queue_iframe(irda_obex, pkt, 11u + oct_len);
}

static void
ias_send_gvc_string(irda_obex_t *irda_obex, irlmp_conn_t *conn, uint16_t obj_id, const char *str)
{
    uint8_t      pkt[128];
    const size_t slen = strlen(str);

    if ((11u + slen) > sizeof(pkt))
        return;

    pkt[0] = conn->slsap;
    pkt[1] = conn->dlsap;
    pkt[2] = IAS_LST_BIT | IAS_GET_VAL_BY_CLASS;
    pkt[3] = IAS_RET_SUCCESS;
    put_be16(&pkt[4], 1);
    put_be16(&pkt[6], obj_id);
    pkt[8]  = IAS_TYPE_STRING;
    pkt[9]  = CHARSET_ASCII;
    pkt[10] = (uint8_t) slen;
    memcpy(&pkt[11], str, slen);

    irlap_queue_iframe(irda_obex, pkt, 11u + (uint32_t) slen);
}

static void
ias_send_error(irda_obex_t *irda_obex, irlmp_conn_t *conn, uint8_t op, uint8_t ret)
{
    uint8_t pkt[4];

    pkt[0] = conn->slsap;
    pkt[1] = conn->dlsap;
    pkt[2] = (uint8_t) (IAS_LST_BIT | (op & IAS_OP_MASK));
    pkt[3] = ret;

    irlap_queue_iframe(irda_obex, pkt, sizeof(pkt));
}

static int
ias_str_eq(const uint8_t *buf, uint32_t len, const char *name)
{
    return (strlen(name) == len) && (memcmp(buf, name, len) == 0);
}

static void
ias_receive_data(irda_obex_t *irda_obex, irlmp_conn_t *conn, const uint8_t *data, uint32_t len)
{
    static const uint8_t lmp_support[3] = { 0x01, 0x00, 0x00 };

    if (len < 1)
        return;

    const uint8_t op = data[0] & IAS_OP_MASK;
    if (op != IAS_GET_VAL_BY_CLASS) {
        ias_send_error(irda_obex, conn, op, IAS_RET_UNSUPPORTED);
        return;
    }

    if (len < 3) {
        ias_send_error(irda_obex, conn, op, IAS_RET_NO_CLASS);
        return;
    }

    const uint8_t class_len = data[1];
    if ((2u + class_len + 1u) > len) {
        ias_send_error(irda_obex, conn, op, IAS_RET_NO_CLASS);
        return;
    }

    const uint8_t *class_name = data + 2;
    const uint8_t  attr_len   = data[2u + class_len];
    if ((2u + class_len + 1u + attr_len) > len) {
        ias_send_error(irda_obex, conn, op, IAS_RET_NO_ATTR);
        return;
    }

    const uint8_t *attr_name = data + 3u + class_len;

    if (ias_str_eq(class_name, class_len, "Device")) {
        if (ias_str_eq(attr_name, attr_len, "DeviceName"))
            ias_send_gvc_string(irda_obex, conn, 1, "IrDA OBEX");
        else if (ias_str_eq(attr_name, attr_len, "IrLMPSupport"))
            ias_send_gvc_octseq(irda_obex, conn, 1, lmp_support, sizeof(lmp_support));
        else
            ias_send_error(irda_obex, conn, op, IAS_RET_NO_ATTR);
    } else if (ias_str_eq(class_name, class_len, "OBEX")) {
        if (ias_str_eq(attr_name, attr_len, "IrDA:TinyTP:LsapSel"))
            ias_send_gvc_int(irda_obex, conn, 2, LSAP_OBEX);
        else
            ias_send_error(irda_obex, conn, op, IAS_RET_NO_ATTR);
    } else if (ias_str_eq(class_name, class_len, "OBEX:IrXfer")) {
        if (ias_str_eq(attr_name, attr_len, "IrDA:TinyTP:LsapSel"))
            ias_send_gvc_int(irda_obex, conn, 3, LSAP_OBEX);
        else
            ias_send_error(irda_obex, conn, op, IAS_RET_NO_ATTR);
    } else {
        ias_send_error(irda_obex, conn, op, IAS_RET_NO_CLASS);
    }
}

static void
irlmp_receive(irda_obex_t *irda_obex, const uint8_t *data, uint32_t len)
{
    if (len < 2)
        return;

    const int     is_ctrl = !!(data[0] & IRLMP_CONTROL_BIT);
    const uint8_t dlsap   = data[0] & 0x7fu;
    const uint8_t slsap   = data[1] & 0x7fu;

    if (is_ctrl) {
        if (len < 4)
            return;

        const uint8_t  opcode    = data[2];
        const uint8_t *user_data = data + 4;
        const uint32_t user_len  = len - 4;

        switch (opcode) {
            case IRLMP_CONNECT_CMD:
                if (dlsap == LSAP_IAS) {
                    irlmp_conn_t *conn = irlmp_alloc_conn(irda_obex, dlsap, slsap);
                    if (conn == NULL) {
                        irlmp_send_ctrl(irda_obex, slsap, dlsap, IRLMP_DISCONNECT,
                                        IRLMP_DISC_NO_LSAP, NULL, 0);
                        return;
                    }
                    conn->is_ttp = 0;
                    irlmp_send_ctrl(irda_obex, slsap, dlsap, IRLMP_CONNECT_CNF, 0x00, NULL, 0);
                } else if (dlsap == LSAP_OBEX) {
                    uint8_t peer_credit = 0;
                    if (user_len >= 1) {
                        peer_credit = user_data[0] & TTP_CREDIT_MASK;
                        if (user_data[0] & TTP_PARAM_BIT) {
                            if ((user_len < 2) || ((2u + user_data[1]) > user_len)) {
                                irlmp_send_ctrl(irda_obex, slsap, dlsap, IRLMP_DISCONNECT,
                                                IRLMP_DISC_NO_LSAP, NULL, 0);
                                return;
                            }
                        }
                    }

                    irlmp_conn_t *conn = irlmp_alloc_conn(irda_obex, dlsap, slsap);
                    if (conn == NULL) {
                        irlmp_send_ctrl(irda_obex, slsap, dlsap, IRLMP_DISCONNECT,
                                        IRLMP_DISC_NO_LSAP, NULL, 0);
                        return;
                    }

                    conn->is_ttp    = 1;
                    conn->tx_credit = peer_credit;
                    const uint8_t ttp_cnf = TTP_INIT_CREDIT;
                    irlmp_send_ctrl(irda_obex, slsap, dlsap, IRLMP_CONNECT_CNF, 0x00,
                                    &ttp_cnf, sizeof(ttp_cnf));
                } else {
                    irlmp_send_ctrl(irda_obex, slsap, dlsap, IRLMP_DISCONNECT,
                                    IRLMP_DISC_NO_LSAP, NULL, 0);
                }
                break;

            case IRLMP_DISCONNECT: {
                irlmp_conn_t *conn = irlmp_find_conn(irda_obex, dlsap, slsap);
                if (conn != NULL)
                    irlmp_free_conn(irda_obex, conn);
                break;
            }

            case IRLMP_ACCESSMODE_CMD: {
                const uint8_t mode_cnf[2] = { 0x00, 0x00 }; /* Success, multiplexed */
                irlmp_send_ctrl(irda_obex, slsap, dlsap, IRLMP_ACCESSMODE_CNF, 0x00,
                                mode_cnf, sizeof(mode_cnf));
                break;
            }

            default:
                break;
        }
        return;
    }

    irlmp_conn_t *conn = irlmp_find_conn(irda_obex, dlsap, slsap);
    if (conn == NULL)
        return;

    if (dlsap == LSAP_IAS)
        ias_receive_data(irda_obex, conn, data + 2, len - 2);
    else if (conn->is_ttp)
        ttp_receive_data(irda_obex, conn, data + 2, len - 2);
}

/* ------------------------------------------------------------------------ */
/* IrLAP frame handling                                                     */
/* ------------------------------------------------------------------------ */

static void
irlap_disconnect_link(irda_obex_t *irda_obex)
{
    irlmp_reset_conns(irda_obex);
    obex_reset_session(irda_obex);

    irda_obex->lap_state          = IRLAP_STATE_NDM;
    irda_obex->connection_address = IRLAP_CBROADCAST;
    irda_obex->peer_baud          = 9600;
    irda_obex->peer_data_size     = 64;
    irda_obex->peer_window_size   = 1;
    irda_obex->tx_xbofs           = SIR_XBOFS_NDM;
    irda_obex->vr                 = 0;
    irda_obex->vs                 = 0;
    irda_obex->va                 = 0;
    irda_obex->tx_next            = 0;
    irda_obex->need_rej           = 0;
    irda_obex->tx_q_head          = 0;
    irda_obex->tx_q_tail          = 0;
    irda_obex->tx_q_count         = 0;
}

static void
irda_obex_process_xid(irda_obex_t *irda_obex, const uint8_t *frame, uint32_t len)
{
    static const uint8_t info[] = { HINT_COMPUTER | HINT_EXTENSION, HINT_OBEX, CHARSET_ASCII,
                                    'I', 'r', 'D', 'A', ' ', 'O', 'B', 'E', 'X' };
    uint8_t              resp[14 + sizeof(info)];

    if (len < 14)
        return;

    const uint8_t  control = frame[1];
    const uint8_t  format  = frame[2];
    const uint32_t source  = get_le32(frame + 3);
    const uint32_t dest    = get_le32(frame + 7);
    const uint8_t  flags   = frame[11];
    const uint8_t  slot    = frame[12];

    if ((format != IRLAP_XID_FORMAT) || !(control & IRLAP_PF_BIT))
        return;

    /* Any slot would do, so always take the first one. */
    if ((slot != 0) || ((dest != IRLAP_BROADCAST) && (dest != irda_obex->address)))
        return;

    irda_obex->address_dest = source;

    resp[0]  = IRLAP_CBROADCAST;
    resp[1]  = IRLAP_XID_RSP | IRLAP_PF_BIT;
    resp[2]  = IRLAP_XID_FORMAT;
    put_le32(&resp[3], irda_obex->address);
    put_le32(&resp[7], irda_obex->address_dest);
    resp[11] = flags;
    resp[12] = slot;
    resp[13] = 0x00;
    memcpy(&resp[14], info, sizeof(info));

    irda_obex_send_frame_xbofs(irda_obex, resp, sizeof(resp), SIR_XBOFS_NDM);
}

static void
irda_obex_process_snrm(irda_obex_t *irda_obex, const uint8_t *frame, uint32_t len)
{
    uint8_t  baud_bit    = IRLAP_BAUD_9600_BIT;
    uint8_t  disc_bit    = IRLAP_DEFAULT_DISC;
    uint16_t peer_size   = 64;
    uint8_t  peer_window = 1;
    uint8_t  peer_bof_b  = 0x01; /* Default: 48 at 115200 */
    int      saw_bofs    = 0;

    if ((len < 11) || !(frame[1] & IRLAP_PF_BIT))
        return;

    const uint32_t source = get_le32(frame + 2);
    const uint32_t dest   = get_le32(frame + 6);
    const uint8_t  ncaddr = frame[10] & IRLAP_CBROADCAST;

    if ((dest != irda_obex->address) || (source == 0) || (source == IRLAP_BROADCAST) ||
        (ncaddr == 0x00) || (ncaddr == IRLAP_CBROADCAST))
        return;

    /* Parse optional TLV negotiation parameters. */
    uint32_t pos = 11;
    while ((pos + 2u) <= len) {
        const uint8_t pi = frame[pos];
        const uint8_t pl = frame[pos + 1u];

        if ((pos + 2u + pl) > len)
            break;

        const uint8_t *pv = &frame[pos + 2u];

        if ((pi == IRLAP_PI_BAUD_RATE) && (pl >= 1)) {
            const uint8_t common = pv[0] & IRLAP_SUPPORTED_BAUDS;
            baud_bit             = (common != 0) ? highest_bit_mask(common) : IRLAP_BAUD_9600_BIT;
        } else if ((pi == IRLAP_PI_LINK_DISC) && (pl >= 1)) {
            const uint8_t sel = highest_bit_mask(pv[0]);
            disc_bit          = (sel != 0) ? sel : IRLAP_DEFAULT_DISC;
        } else if ((pi == IRLAP_PI_DATA_SIZE) && (pl >= 1)) {
            peer_size = data_size_from_bits(pv[0]);
        } else if ((pi == IRLAP_PI_WINDOW_SIZE) && (pl >= 1)) {
            peer_window = window_size_from_bits(pv[0]);
        } else if ((pi == IRLAP_PI_ADD_BOFS) && (pl >= 1)) {
            peer_bof_b = pv[0];
            saw_bofs   = 1;
        }

        pos += 2u + pl;
    }

    const uint32_t baud = baud_from_bit(baud_bit);

    /* Reset any previous link state and respond with UA using NDM framing. */
    irlap_disconnect_link(irda_obex);

    uint8_t ua[10 + 21];
    ua[0] = IRLAP_CBROADCAST;
    ua[1] = IRLAP_UA_RSP | IRLAP_PF_BIT;
    put_le32(&ua[2], irda_obex->address);
    put_le32(&ua[6], source);

    uint32_t ulen = 10;
    ua[ulen++]    = IRLAP_PI_BAUD_RATE;
    ua[ulen++]    = 1;
    ua[ulen++]    = baud_bit;
    ua[ulen++]    = IRLAP_PI_MAX_TURN_TIME;
    ua[ulen++]    = 1;
    ua[ulen++]    = 0x01; /* 500 ms */
    ua[ulen++]    = IRLAP_PI_DATA_SIZE;
    ua[ulen++]    = 1;
    ua[ulen++]    = 0x20; /* 2048 bytes */
    ua[ulen++]    = IRLAP_PI_WINDOW_SIZE;
    ua[ulen++]    = 1;
    ua[ulen++]    = 0x40; /* 7 frames */
    ua[ulen++]    = IRLAP_PI_ADD_BOFS;
    ua[ulen++]    = 1;
    ua[ulen++]    = 0x80; /* 0 extra BOFs */
    ua[ulen++]    = IRLAP_PI_MIN_TURN_TIME;
    ua[ulen++]    = 1;
    ua[ulen++]    = 0x80; /* 0 ms */
    ua[ulen++]    = IRLAP_PI_LINK_DISC;
    ua[ulen++]    = 1;
    ua[ulen++]    = disc_bit;

    irda_obex_send_frame_xbofs(irda_obex, ua, ulen, SIR_XBOFS_NDM);

    irda_obex->lap_state          = IRLAP_STATE_NRM;
    irda_obex->connection_address = ncaddr;
    irda_obex->address_dest       = source;
    irda_obex->peer_baud          = baud;
    irda_obex->peer_data_size     = peer_size;
    irda_obex->peer_window_size   = peer_window;
    irda_obex->tx_xbofs           = saw_bofs ? xbofs_from_bits(peer_bof_b, baud)
                                             : ((baud == 9600) ? SIR_XBOFS_NDM : xbofs_from_bits(0x01, baud));

    irda_obex_log(irda_obex->log, "IrLAP connected: caddr=%02X baud=%u data=%u win=%u xbofs=%u\n",
                  ncaddr, baud, peer_size, peer_window, irda_obex->tx_xbofs);
}

static void
irda_obex_process_test(irda_obex_t *irda_obex, const uint8_t *frame, uint32_t len)
{
    uint8_t resp[2 + IRLAP_MAX_FRAME_DATA];

    if (!(frame[1] & IRLAP_PF_BIT) || (len > sizeof(resp)))
        return;

    if (len >= 10) {
        const uint32_t source = get_le32(frame + 2);
        const uint32_t dest   = get_le32(frame + 6);

        if ((dest != IRLAP_BROADCAST) && (dest != irda_obex->address))
            return;

        resp[0] = (uint8_t) (frame[0] & IRLAP_CBROADCAST);
        resp[1] = IRLAP_TEST_RSP | IRLAP_PF_BIT;
        put_le32(&resp[2], irda_obex->address);
        put_le32(&resp[6], source);
        if (len > 10)
            memcpy(&resp[10], frame + 10, len - 10);
        irda_obex_send_frame(irda_obex, resp, len);
    } else if (irda_obex->lap_state == IRLAP_STATE_NRM) {
        resp[0] = irda_obex->connection_address;
        resp[1] = IRLAP_TEST_RSP | IRLAP_PF_BIT;
        if (len > 2)
            memcpy(&resp[2], frame + 2, len - 2);
        irda_obex_send_frame(irda_obex, resp, len);
    }
}

static void
irda_obex_process_frame(irda_obex_t *irda_obex)
{
    uint16_t fcs = FCS_INIT;
    uint32_t len;

    irda_obex_log(irda_obex->log, "Received frame of %u bytes\n", irda_obex->data_count);

    /* The address, the control field and the FCS are always there. */
    if (irda_obex->data_count < (2 + FCS_SIZE))
        return;

    for (uint32_t i = 0; i < irda_obex->data_count; i++)
        fcs = irda_obex_fcs(fcs, irda_obex->data[i]);

    if (fcs != FCS_GOOD) {
        irda_obex_log(irda_obex->log, "Discarding frame with bad FCS\n");
        return;
    }

    len = irda_obex->data_count - FCS_SIZE;

    const uint8_t caddr    = irda_obex->data[0];
    const uint8_t addr     = caddr & IRLAP_CBROADCAST;
    const int     is_cmd   = !!(caddr & IRLAP_CMD_FRAME);
    const uint8_t control  = irda_obex->data[1];
    const int     pf       = !!(control & IRLAP_PF_BIT);

    irda_obex_log(irda_obex->log, "Connection address: %02X, control: %02X\n", caddr, control);

    if (!is_cmd)
        return;

    if (irda_obex->lap_state == IRLAP_STATE_NDM) {
        if (addr != IRLAP_CBROADCAST)
            return;

        switch (control & ~IRLAP_PF_BIT) {
            case IRLAP_XID_CMD:
                irda_obex_process_xid(irda_obex, irda_obex->data, len);
                break;

            case IRLAP_SNRM_CMD:
                irda_obex_process_snrm(irda_obex, irda_obex->data, len);
                break;

            case IRLAP_DISC_CMD:
                if (pf) {
                    const uint8_t dm[2] = { IRLAP_CBROADCAST, IRLAP_DM_RSP | IRLAP_PF_BIT };
                    irda_obex_send_frame_xbofs(irda_obex, dm, sizeof(dm), SIR_XBOFS_NDM);
                }
                break;

            case IRLAP_TEST_CMD:
                irda_obex_process_test(irda_obex, irda_obex->data, len);
                break;

            default:
                break;
        }
        return;
    }

    /* Normal Response Mode (NRM). */
    if ((addr == IRLAP_CBROADCAST) && ((control & ~IRLAP_PF_BIT) == IRLAP_SNRM_CMD)) {
        irda_obex_process_snrm(irda_obex, irda_obex->data, len);
        return;
    }

    if (addr != irda_obex->connection_address)
        return;

    if ((control & 0x01u) == 0) {
        /* I-frame. */
        const uint8_t nr = (uint8_t) ((control >> 5) & 7u);
        const uint8_t ns = (uint8_t) ((control >> 1) & 7u);

        irlap_ack_tx(irda_obex, nr);

        if (ns == irda_obex->vr) {
            irda_obex->vr       = (uint8_t) ((irda_obex->vr + 1u) & 7u);
            irda_obex->need_rej = 0;
            if (len > 2)
                irlmp_receive(irda_obex, irda_obex->data + 2, len - 2);
        } else if (ns != (uint8_t) ((irda_obex->vr - 1u) & 7u)) {
            irda_obex->need_rej = 1;
        }

        if (pf) {
            ttp_pump_all(irda_obex);
            if (irda_obex->need_rej) {
                irda_obex->need_rej = 0;
                irlap_send_s_frame(irda_obex, IRLAP_REJ);
            } else if (irlap_flush_tx(irda_obex) == 0) {
                irlap_send_s_frame(irda_obex, IRLAP_RR);
            }
        }
        return;
    }

    if ((control & 0x03u) == 0x01u) {
        /* S-frame. */
        const uint8_t nr    = (uint8_t) ((control >> 5) & 7u);
        const uint8_t scode = control & IRLAP_S_MASK;

        switch (scode) {
            case IRLAP_RR:
                irlap_ack_tx(irda_obex, nr);
                if (pf) {
                    ttp_pump_all(irda_obex);
                    if (irlap_flush_tx(irda_obex) == 0)
                        irlap_send_s_frame(irda_obex, IRLAP_RR);
                }
                break;

            case IRLAP_RNR:
                irlap_ack_tx(irda_obex, nr);
                if (pf)
                    irlap_send_s_frame(irda_obex, IRLAP_RR);
                break;

            case IRLAP_REJ:
                if (irlap_ack_tx(irda_obex, nr))
                    irda_obex->tx_next = irda_obex->va;
                if (pf) {
                    ttp_pump_all(irda_obex);
                    if (irlap_flush_tx(irda_obex) == 0)
                        irlap_send_s_frame(irda_obex, IRLAP_RR);
                }
                break;

            case IRLAP_SREJ: {
                const uint8_t in_flight = (uint8_t) ((irda_obex->vs - irda_obex->va) & 7u);
                const uint8_t offset    = (uint8_t) ((nr - irda_obex->va) & 7u);
                if (pf) {
                    if (offset < in_flight)
                        irlap_send_unacked_iframe(irda_obex, nr, 1);
                    else
                        irlap_send_s_frame(irda_obex, IRLAP_RR);
                }
                break;
            }

            default:
                break;
        }
        return;
    }

    /* U-frame in NRM. */
    switch (control & ~IRLAP_PF_BIT) {
        case IRLAP_DISC_CMD:
            if (pf) {
                const uint8_t ua[2] = { irda_obex->connection_address, IRLAP_UA_RSP | IRLAP_PF_BIT };
                irda_obex_send_frame(irda_obex, ua, sizeof(ua));
            }
            irlap_disconnect_link(irda_obex);
            break;

        case IRLAP_SNRM_CMD:
            irda_obex_process_snrm(irda_obex, irda_obex->data, len);
            break;

        case IRLAP_TEST_CMD:
            irda_obex_process_test(irda_obex, irda_obex->data, len);
            break;

        default:
            break;
    }
}

static void
irda_obex_receive(void *priv, uint8_t data)
{
    irda_obex_t *irda_obex = (irda_obex_t *) priv;

    switch (data) {
        case SIR_BOF:
            /* This may be one of several, or abandon an unfinished frame. */
            irda_obex->in_frame        = 1;
            irda_obex->complement_next = 0;
            irda_obex->data_count      = 0;
            return;

        case SIR_EOF:
            /* A control escape right before the end aborts the frame. */
            if (irda_obex->in_frame && !irda_obex->complement_next)
                irda_obex_process_frame(irda_obex);

            irda_obex->in_frame        = 0;
            irda_obex->complement_next = 0;
            irda_obex->data_count      = 0;
            return;

        case SIR_CE:
            irda_obex->complement_next = irda_obex->in_frame;
            return;

        default:
            break;
    }

    if (!irda_obex->in_frame)
        return;

    if (irda_obex->complement_next) {
        data ^= SIR_TRANS;
        irda_obex->complement_next = 0;
    }

    /* Too long to be a frame, wait for the next one. */
    if (irda_obex->data_count >= sizeof(irda_obex->data)) {
        irda_obex->in_frame   = 0;
        irda_obex->data_count = 0;
        return;
    }

    irda_obex->data[irda_obex->data_count++] = data;
}

void
irda_obex_set_inbox_dir(void *priv, const char *dir)
{
    irda_obex_t *irda_obex = (irda_obex_t *) priv;

    if (irda_obex == NULL)
        return;

    if ((dir == NULL) || (dir[0] == '\0'))
        irda_obex->inbox_dir[0] = '\0';
    else
        snprintf(irda_obex->inbox_dir, sizeof(irda_obex->inbox_dir), "%s", dir);
}

static void
irda_obex_reset(void *priv)
{
    irda_obex_t *irda_obex = (irda_obex_t *) priv;

    irda_obex->in_frame        = 0;
    irda_obex->complement_next = 0;
    irda_obex->data_count      = 0;
    irda_obex->address_dest    = 0;
    irlap_disconnect_link(irda_obex);
}

static void *
irda_obex_init(UNUSED(const device_t *info))
{
    irda_obex_t *irda_obex = (irda_obex_t *) calloc(1, sizeof(irda_obex_t));

    irda_obex->irda.write = irda_obex_receive;
    irda_obex->irda.priv  = irda_obex;
    irda_obex->log        = log_open("IrDA OBEX");
    irda_register_device(&irda_obex->irda);

    irda_obex_reset(irda_obex);

    /* The device address must not be mistaken for the broadcast or null address. */
    do {
        irda_obex->address = (uint32_t) random_generate() | ((uint32_t) random_generate() << 8) |
                             ((uint32_t) random_generate() << 16) | ((uint32_t) random_generate() << 24);
    } while ((irda_obex->address == 0) || (irda_obex->address == IRLAP_BROADCAST));

    return irda_obex;
}

static void
irda_obex_close(void *priv)
{
    irda_obex_t *irda_obex = (irda_obex_t *) priv;

    irda_unregister_device(&irda_obex->irda);
    irlap_disconnect_link(irda_obex);

    log_close(irda_obex->log);
    free(irda_obex);
}

const device_t irda_obex_device = {
    .name          = "IrDA OBEX device",
    .internal_name = "irda_obex",
    .flags         = DEVICE_COM | DEVICE_HOTPLUG, /* Comes and goes with its dongle. */
    .local         = 0,
    .init          = irda_obex_init,
    .close         = irda_obex_close,
    .reset         = irda_obex_reset,
    .available     = NULL,
    .speed_changed = NULL,
    .force_redraw  = NULL,
    .config        = NULL
};

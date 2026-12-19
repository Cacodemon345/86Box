#include <gtest/gtest.h>

#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

extern "C" {
#define HAVE_STDARG_H
#include <86box/86box.h>
#include <86box/device.h>
#include <86box/timer.h>
#include <86box/char.h>
#include <86box/serial.h>
#include <86box/irda.h>
#include <86box/path.h>
#include <86box/plat.h>
#include <86box/random.h>
}

// The ESI-9680, ACTiSYS IR-220L/IR-220L+, Tekram IR-210B, and generic HPSIR
// transceivers plus the IrDA OBEX device, tested through the real serial host
// layer and chardev backend.

namespace {

constexpr uint8_t BOF  = 0xc0;
constexpr uint8_t EOF_ = 0xc1;
constexpr uint8_t CE   = 0x7d;
constexpr uint8_t XBOF = 0xff;

constexpr double PERIOD_2400   = 1000000.0 / 240.0;
constexpr double PERIOD_9600   = 1000000.0 / 960.0;
constexpr double PERIOD_19200  = 1000000.0 / 1920.0;
constexpr double PERIOD_38400  = 1000000.0 / 3840.0;
constexpr double PERIOD_57600  = 1000000.0 / 5760.0;
constexpr double PERIOD_115200 = 1000000.0 / 11520.0;

constexpr uint8_t CADDR_CONN = 0x12;

serial_endpoint_t chips[2];

pc_timer_t          *dongle_timers[2];
pc_timer_t          *obex_disc_timers[2];
double               timer_periods[2];
double               disc_timer_periods[2];
bool                 timer_running[2];
bool                 disc_timer_running[2];
std::vector<uint8_t> random_bytes;
size_t               random_pos;
char_port_t         *active_port;
int                  cfg_peer;
std::string          cfg_inbox_dir;

enum {
    DEV_NONE = 0,
    DEV_ESI9680,
    DEV_ACTISYS_220L,
    DEV_ACTISYS_220L_PLUS,
    DEV_TEKRAM_210B,
    DEV_HPSIR
};

struct added_t {
    const device_t *dev;
    void           *priv;
    int             inst;
};
std::vector<added_t> added;
int                  current_inst;

const serial_port_ops_t chip_ops = {};

uint16_t
fcs_byte(uint16_t fcs, uint8_t byte)
{
    fcs ^= byte;
    for (int i = 0; i < 8; i++)
        fcs = (fcs & 1) ? ((fcs >> 1) ^ 0x8408) : (fcs >> 1);
    return fcs;
}

uint16_t
fcs_of(const std::vector<uint8_t> &data)
{
    uint16_t fcs = 0xffff;
    for (uint8_t byte : data)
        fcs = fcs_byte(fcs, byte);
    return static_cast<uint16_t>(~fcs);
}

void
put_escaped(std::vector<uint8_t> &out, uint8_t byte)
{
    if ((byte == BOF) || (byte == EOF_) || (byte == CE)) {
        out.push_back(CE);
        byte ^= 0x20;
    }
    out.push_back(byte);
}

std::vector<uint8_t>
wrap(const std::vector<uint8_t> &frame, uint16_t fcs_xor = 0)
{
    std::vector<uint8_t> out(10, XBOF);
    uint16_t             fcs = fcs_of(frame) ^ fcs_xor;

    out.push_back(BOF);
    for (uint8_t byte : frame)
        put_escaped(out, byte);
    put_escaped(out, fcs & 0xff);
    put_escaped(out, fcs >> 8);
    out.push_back(EOF_);
    return out;
}

void
put_le32(std::vector<uint8_t> &out, uint32_t val)
{
    for (int i = 0; i < 4; i++)
        out.push_back(static_cast<uint8_t>((val >> (i * 8)) & 0xff));
}

void
put_be16(std::vector<uint8_t> &out, uint16_t val)
{
    out.push_back(static_cast<uint8_t>((val >> 8) & 0xff));
    out.push_back(static_cast<uint8_t>(val & 0xff));
}

uint32_t
get_le32(const std::vector<uint8_t> &data, size_t pos)
{
    return data[pos] | (data[pos + 1] << 8) | (data[pos + 2] << 16) |
           (static_cast<uint32_t>(data[pos + 3]) << 24);
}

uint16_t
get_be16(const std::vector<uint8_t> &data, size_t pos)
{
    return static_cast<uint16_t>((static_cast<uint16_t>(data[pos]) << 8) | data[pos + 1]);
}

uint32_t
get_be32(const std::vector<uint8_t> &data, size_t pos)
{
    return (static_cast<uint32_t>(data[pos]) << 24) |
           (static_cast<uint32_t>(data[pos + 1]) << 16) |
           (static_cast<uint32_t>(data[pos + 2]) << 8) |
           static_cast<uint32_t>(data[pos + 3]);
}

std::vector<uint8_t>
xid_cmd(uint32_t source, uint32_t dest = 0xffffffff, uint8_t slot = 0)
{
    std::vector<uint8_t> frame = { 0xff, 0x3f, 0x01 };
    put_le32(frame, source);
    put_le32(frame, dest);
    frame.push_back(0x02); /* 8 slots. */
    frame.push_back(slot);
    frame.push_back(0x00);
    return frame;
}

std::vector<uint8_t>
snrm_cmd(uint32_t source, uint32_t dest, uint8_t ncaddr,
         const std::vector<uint8_t> &params = {})
{
    std::vector<uint8_t> frame = { 0xff, 0x93 };
    put_le32(frame, source);
    put_le32(frame, dest);
    frame.push_back(ncaddr);
    frame.insert(frame.end(), params.begin(), params.end());
    return frame;
}

std::vector<uint8_t>
i_frame(uint8_t caddr, uint8_t nr, uint8_t ns, bool pf, const std::vector<uint8_t> &payload)
{
    std::vector<uint8_t> frame;
    frame.push_back(static_cast<uint8_t>(caddr | 0x01));
    frame.push_back(static_cast<uint8_t>(((nr & 7) << 5) | (pf ? 0x10 : 0) | ((ns & 7) << 1)));
    frame.insert(frame.end(), payload.begin(), payload.end());
    return frame;
}

std::vector<uint8_t>
s_frame(uint8_t caddr, uint8_t nr, uint8_t code, bool pf = true)
{
    return {
        static_cast<uint8_t>(caddr | 0x01),
        static_cast<uint8_t>(((nr & 7) << 5) | (pf ? 0x10 : 0) | code)
    };
}

std::vector<uint8_t>
obex_name_hdr(const std::string &ascii)
{
    std::vector<uint8_t> h    = { 0x01 };
    const uint16_t       hlen = static_cast<uint16_t>(3 + (ascii.size() + 1) * 2);
    put_be16(h, hlen);
    for (char ch : ascii) {
        h.push_back(0x00);
        h.push_back(static_cast<uint8_t>(ch));
    }
    h.push_back(0x00);
    h.push_back(0x00);
    return h;
}

std::vector<uint8_t>
obex_bytes_hdr(uint8_t hid, const std::vector<uint8_t> &bytes)
{
    std::vector<uint8_t> h = { hid };
    put_be16(h, static_cast<uint16_t>(3 + bytes.size()));
    h.insert(h.end(), bytes.begin(), bytes.end());
    return h;
}

std::vector<uint8_t>
obex_type_hdr(const std::string &mime)
{
    std::vector<uint8_t> bytes(mime.begin(), mime.end());
    bytes.push_back(0x00);
    return obex_bytes_hdr(0x42, bytes);
}

std::vector<uint8_t>
obex_pkt(uint8_t opcode, const std::vector<uint8_t> &body)
{
    std::vector<uint8_t> p = { opcode };
    put_be16(p, static_cast<uint16_t>(3 + body.size()));
    p.insert(p.end(), body.begin(), body.end());
    return p;
}

std::vector<uint8_t>
ias_gvc_req(uint8_t slsap, const std::string &cls, const std::string &attr)
{
    std::vector<uint8_t> p = { 0x00, slsap, 0x84, static_cast<uint8_t>(cls.size()) };
    p.insert(p.end(), cls.begin(), cls.end());
    p.push_back(static_cast<uint8_t>(attr.size()));
    p.insert(p.end(), attr.begin(), attr.end());
    return p;
}

std::vector<std::vector<uint8_t>>
unwrap(const std::vector<uint8_t> &stream)
{
    std::vector<std::vector<uint8_t>> frames;
    std::vector<uint8_t>              cur;
    bool                              in_frame = false;
    bool                              escape   = false;

    for (uint8_t byte : stream) {
        if (byte == BOF) {
            in_frame = true;
            escape   = false;
            cur.clear();
        } else if (byte == EOF_) {
            uint16_t fcs = 0xffff;
            for (uint8_t b : cur)
                fcs = fcs_byte(fcs, b);
            if (in_frame && (cur.size() >= 2) && (fcs == 0xf0b8)) {
                cur.resize(cur.size() - 2);
                frames.push_back(cur);
            }
            in_frame = false;
        } else if (byte == CE) {
            escape = true;
        } else if (in_frame) {
            cur.push_back(escape ? (byte ^ 0x20) : byte);
            escape = false;
        }
    }
    return frames;
}

std::string
read_file_contents(const std::filesystem::path &path)
{
    std::ifstream ifs(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
}

void
write_file_contents(const std::filesystem::path &path, const std::string &content)
{
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
}

int
find_timer_idx(pc_timer_t *timer, bool &is_disc)
{
    for (int i = 0; i < 2; i++) {
        if (dongle_timers[i] == timer) {
            is_disc = false;
            return i;
        }
        if (obex_disc_timers[i] == timer) {
            is_disc = true;
            return i;
        }
    }
    return -1;
}

} // namespace

extern "C" {

uint64_t tsc;
uint64_t TIMER_USEC = 1;

void pclog(const char *, ...) { }
void pclog_ex(const char *, va_list) { }

void
timer_enable(pc_timer_t *timer)
{
    timer->flags |= TIMER_ENABLED;
}

void
timer_disable(pc_timer_t *timer)
{
    timer->flags &= ~TIMER_ENABLED;
    bool is_disc  = false;
    const int idx = find_timer_idx(timer, is_disc);
    if (idx >= 0) {
        if (is_disc)
            disc_timer_running[idx] = false;
        else
            timer_running[idx] = false;
    }
}

void
timer_add(pc_timer_t *timer, void (*callback)(void *priv), void *priv, int)
{
    memset(timer, 0, sizeof(*timer));
    timer->callback = callback;
    timer->priv     = priv;
    const int idx   = (current_inst > 0) ? (current_inst - 1) : 0;
    if (idx >= 2)
        return;

    if (!added.empty() && (added.back().dev == &irda_obex_device))
        obex_disc_timers[idx] = timer;
    else
        dongle_timers[idx] = timer;
}

void
timer_on_auto(pc_timer_t *timer, double period)
{
    bool is_disc  = false;
    const int idx = find_timer_idx(timer, is_disc);
    if (idx >= 0) {
        if (is_disc) {
            disc_timer_periods[idx] = period;
            disc_timer_running[idx] = true;
        } else {
            timer_periods[idx] = period;
            timer_running[idx] = true;
        }
    }
    timer_enable(timer);
}

void
timer_stop(pc_timer_t *timer)
{
    timer_disable(timer);
}

uint8_t
random_generate(void)
{
    return random_bytes[random_pos++ % random_bytes.size()];
}

int
device_get_instance(void)
{
    return current_inst;
}

int
device_get_config_int(const char *name)
{
    if (strcmp(name, "peer") == 0)
        return cfg_peer;
    return 0;
}

const char *
device_get_config_string(const char *name)
{
    if (strcmp(name, "inbox_dir") == 0)
        return cfg_inbox_dir.c_str();
    return "";
}

void *
device_add_inst(const device_t *dev, int inst)
{
    int const    saved = current_inst;
    size_t const slot  = added.size();

    added.push_back({ dev, nullptr, inst });

    current_inst = inst;
    void *priv   = dev->init(dev);
    current_inst = saved;

    added[slot].priv = priv;
    return priv;
}

void
device_close_by_flags_inst(uint32_t flags, int inst)
{
    for (size_t i = added.size(); i-- > 0;) {
        if (((added[i].dev->flags & flags) == flags) && ((inst == -1) || (added[i].inst == inst))) {
            added[i].dev->close(added[i].priv);
            added.erase(added.begin() + i);
        }
    }
}

void *
char_init(char_port_t *port, const device_t *device, int instance)
{
    active_port = port;
    void *priv  = device_add_inst(device, instance);
    active_port = nullptr;
    return priv;
}

char_port_t *
char_attach(uint32_t flags, size_t (*read)(uint8_t *, size_t, void *), size_t (*write)(uint8_t *, size_t, void *),
            uint32_t (*status)(void *), void (*control)(uint32_t, void *), void (*port_config)(void *), void *priv)
{
    active_port->chardev = { flags, priv, read, write, status, control, port_config };
    return active_port;
}

void char_update_status(char_port_t *) { }

const device_t *
char_get_device(int id)
{
    switch (id) {
        case DEV_ESI9680:
            return &esi9680_device;
        case DEV_ACTISYS_220L:
            return &actisys_ir220l_device;
        case DEV_ACTISYS_220L_PLUS:
            return &actisys_ir220l_plus_device;
        case DEV_TEKRAM_210B:
            return &tekram_ir210b_device;
        case DEV_HPSIR:
            return &hpsir_device;
        default:
            return nullptr;
    }
}

void *char_log_open(char_port_t *, char *) { return nullptr; }
void *log_open(const char *) { return nullptr; }
void log_close(void *) { }

FILE *
plat_fopen(const char *path, const char *mode)
{
    return fopen(path, mode);
}

void
path_append_filename(char *dest, const char *s1, const char *s2)
{
    const size_t len = strlen(s1);
    if ((len > 0) && (s1[len - 1] == '/'))
        snprintf(dest, 1024, "%s%s", s1, s2);
    else
        snprintf(dest, 1024, "%s/%s", s1, s2);
}
}

class IrdaTest : public testing::Test {
protected:
    void SetUp() override
    {
        serial_devices_close(0);
        memset(com_ports, 0, sizeof(com_ports));
        serial_endpoint_init(&chips[0], &chips[0], &chip_ops);
        serial_endpoint_init(&chips[1], &chips[1], &chip_ops);
        com_ports[0].ep = &chips[0];

        irda_reset();
        memset(dongle_timers, 0, sizeof(dongle_timers));
        memset(obex_disc_timers, 0, sizeof(obex_disc_timers));
        memset(timer_periods, 0, sizeof(timer_periods));
        memset(disc_timer_periods, 0, sizeof(disc_timer_periods));
        memset(timer_running, 0, sizeof(timer_running));
        memset(disc_timer_running, 0, sizeof(disc_timer_running));
        random_bytes = { 0x11, 0x22, 0x33, 0x44 };
        random_pos   = 0;
        cfg_peer     = 1;
        cfg_inbox_dir.clear();
        added.clear();
        rx.clear();
        tx_ns     = 0;
        tx_vr     = 0;
        peer_addr = 0x44332211u;
    }

    void TearDown() override
    {
        device_close_by_flags_inst(0, -1);
        if (!temp_dir.empty()) {
            std::error_code ec;
            std::filesystem::remove_all(temp_dir, ec);
            temp_dir.clear();
        }
    }

    std::filesystem::path make_temp_dir()
    {
        auto p = std::filesystem::temp_directory_path() /
                 ("86box_irda_test_" + std::to_string(reinterpret_cast<uintptr_t>(this)));
        std::filesystem::remove_all(p);
        std::filesystem::create_directories(p);
        temp_dir = p;
        return p;
    }

    void open_dongle(int dev_id = DEV_ESI9680, int port = 0)
    {
        com_ports[port].device = dev_id;
        serial_devices_init();
        if (!added.empty())
            priv = added[0].priv;
    }

    void control(uint32_t flags, int port = 0) { chips[port].be->control(chips[port].be->priv, flags); }
    void power_on(uint32_t lines = CHAR_COM_RTS, int port = 0) { control(lines, port); }

    uint32_t status(int port = 0) { return chips[port].be->status(chips[port].be->priv); }
    bool     lines_up(int port = 0) { return status(port) == (CHAR_COM_CTS | CHAR_COM_DSR | CHAR_COM_DCD); }

    void send(const std::vector<uint8_t> &bytes, int port = 0)
    {
        for (uint8_t byte : bytes)
            chips[port].be->write_byte(chips[port].be->priv, byte);
    }

    int poll(int port = 0) { return chips[port].be->read_byte(chips[port].be->priv); }

    void tick(int idx = 0)
    {
        timer_disable(dongle_timers[idx]);
        dongle_timers[idx]->callback(dongle_timers[idx]->priv);
    }

    void drain(int max = 8000, int idx = 0)
    {
        while ((max-- > 0) && (dongle_timers[idx] != nullptr) && timer_is_enabled(dongle_timers[idx])) {
            tick(idx);
            int const val = poll(idx);
            if (val >= 0)
                rx.push_back(static_cast<uint8_t>(val));
        }
    }

    std::vector<std::vector<uint8_t>> transact(const std::vector<uint8_t> &frame, int port = 0)
    {
        rx.clear();
        send(wrap(frame), port);
        drain(16000, port);
        return unwrap(rx);
    }

    std::vector<std::vector<uint8_t>> discover(uint32_t source = 0x01020304,
                                               uint32_t dest = 0xffffffff, uint8_t slot = 0, int port = 0)
    {
        return transact(xid_cmd(source, dest, slot), port);
    }

    std::vector<std::vector<uint8_t>> connect_lap(
        const std::vector<uint8_t> &params = { 0x01, 0x01, 0x3f, 0x83, 0x01, 0x3f, 0x84, 0x01, 0x7f, 0x85, 0x01, 0x80 })
    {
        tx_ns = 0;
        tx_vr = 0;
        return transact(snrm_cmd(0x01020304, peer_addr, CADDR_CONN, params));
    }

    std::vector<std::vector<uint8_t>> send_i(const std::vector<uint8_t> &payload, bool pf = true)
    {
        auto frames = transact(i_frame(CADDR_CONN, tx_vr, tx_ns, pf, payload));
        tx_ns       = static_cast<uint8_t>((tx_ns + 1) & 7);
        for (const auto &f : frames) {
            if ((f.size() >= 2) && ((f[1] & 1) == 0)) {
                const uint8_t ns = (f[1] >> 1) & 7;
                if (ns == tx_vr)
                    tx_vr = static_cast<uint8_t>((tx_vr + 1) & 7);
            }
        }
        return frames;
    }

    std::vector<std::vector<uint8_t>> poll_rr(uint8_t code = 0x01)
    {
        auto frames = transact(s_frame(CADDR_CONN, tx_vr, code, true));
        for (const auto &f : frames) {
            if ((f.size() >= 2) && ((f[1] & 1) == 0)) {
                const uint8_t ns = (f[1] >> 1) & 7;
                if (ns == tx_vr)
                    tx_vr = static_cast<uint8_t>((tx_vr + 1) & 7);
            }
        }
        return frames;
    }

    void connect_obex_ttp(uint8_t slsap = 0x10, uint8_t initial_credit = 4)
    {
        auto cnf = send_i({ 0x80 | 0x04, slsap, 0x01, 0x00, initial_credit });
        ASSERT_EQ(cnf.size(), 1u);
        ASSERT_GE(cnf[0].size(), 7u);
        EXPECT_EQ(cnf[0][2], 0x80 | slsap);
        EXPECT_EQ(cnf[0][3], 0x04);
        EXPECT_EQ(cnf[0][4], 0x81);
        EXPECT_EQ(cnf[0][5], 0x00);
        EXPECT_GT(cnf[0][6], 0u);
    }

    std::vector<uint8_t> send_obex(const std::vector<uint8_t> &pkt, uint8_t slsap = 0x10, uint8_t credit = 4)
    {
        std::vector<uint8_t> lmp = { 0x04, slsap, credit };
        lmp.insert(lmp.end(), pkt.begin(), pkt.end());
        auto frames = send_i(lmp);
        std::vector<uint8_t> out;
        for (const auto &f : frames) {
            if ((f.size() >= 5) && ((f[1] & 1) == 0) && (f[2] == slsap) && (f[3] == 0x04))
                out.insert(out.end(), f.begin() + 5, f.end());
        }
        return out;
    }

    uint8_t negotiated_baud_bit(const std::vector<uint8_t> &ua)
    {
        for (size_t pos = 10; pos + 2 <= ua.size();) {
            uint8_t pi = ua[pos];
            uint8_t pl = ua[pos + 1];
            if (pi == 0x01 && pl >= 1)
                return ua[pos + 2];
            pos += 2 + pl;
        }
        return 0;
    }

    void                 *priv      = nullptr;
    uint32_t              peer_addr = 0x44332211u;
    uint8_t               tx_ns     = 0;
    uint8_t               tx_vr     = 0;
    std::vector<uint8_t>  rx;
    std::filesystem::path temp_dir;
};

/* --- ESI-9680 & SIR framing/discovery tests --- */

TEST(IrdaFcs, MatchesTheX25CheckValue)
{
    EXPECT_EQ(fcs_of({ '1', '2', '3', '4', '5', '6', '7', '8', '9' }), 0x906e);
}

TEST_F(IrdaTest, StaysOffUntilPowered)
{
    open_dongle();

    EXPECT_EQ(status(), 0u);
    EXPECT_FALSE(timer_is_enabled(dongle_timers[0]));
}

TEST_F(IrdaTest, LinesSelectTheSpeed)
{
    struct {
        uint32_t lines;
        double   period;
    } const speeds[] = {
        { CHAR_COM_RTS, PERIOD_9600 },
        { CHAR_COM_DTR, PERIOD_19200 },
        { CHAR_COM_DTR | CHAR_COM_RTS, PERIOD_115200 },
    };

    open_dongle();

    for (const auto &speed : speeds) {
        power_on(speed.lines);
        EXPECT_TRUE(lines_up());

        ASSERT_EQ(discover().size(), 1u);
        EXPECT_NEAR(timer_periods[0], speed.period, 0.001);
    }

    control(0);
    EXPECT_EQ(status(), 0u);
}

TEST_F(IrdaTest, BreakAloneDoesNotDisturbDelivery)
{
    open_dongle();
    power_on();

    send(wrap(xid_cmd(1)));
    double const before = timer_periods[0];

    control(CHAR_COM_RTS | CHAR_COM_BREAK);
    EXPECT_TRUE(timer_is_enabled(dongle_timers[0]));
    EXPECT_EQ(timer_periods[0], before);
}

TEST_F(IrdaTest, AnswersDiscovery)
{
    open_dongle();
    power_on();

    auto const frames = discover(0xaabbccdd);
    ASSERT_EQ(frames.size(), 1u);

    auto const &frame = frames[0];
    ASSERT_EQ(frame.size(), 14u + 12u);

    EXPECT_EQ(frame[0], 0xfe);
    EXPECT_EQ(frame[1], 0xbf);
    EXPECT_EQ(frame[2], 0x01);
    EXPECT_EQ(get_le32(frame, 3), 0x44332211u);
    EXPECT_EQ(get_le32(frame, 7), 0xaabbccddu);
    EXPECT_EQ(frame[11], 0x02);
    EXPECT_EQ(frame[12], 0x00);
    EXPECT_EQ(frame[13], 0x00);
    EXPECT_EQ(frame[14], 0x84);
    EXPECT_EQ(frame[15], 0x20);
    EXPECT_EQ(frame[16], 0x00);
    EXPECT_EQ(std::string(frame.begin() + 17, frame.end()), "IrDA OBEX");
}

TEST_F(IrdaTest, StartsTheResponseWithExtraBofs)
{
    open_dongle();
    power_on();

    discover();
    ASSERT_GE(rx.size(), 11u);
    for (int i = 0; i < 10; i++)
        EXPECT_EQ(rx[i], XBOF);
    EXPECT_EQ(rx[10], BOF);
}

TEST_F(IrdaTest, AddressIsStableAcrossDiscoveries)
{
    open_dongle();
    power_on();

    auto const first = discover();
    ASSERT_EQ(first.size(), 1u);
    uint32_t const address = get_le32(first[0], 3);

    auto const second = discover(0x01020304, address);
    ASSERT_EQ(second.size(), 1u);
    EXPECT_EQ(get_le32(second[0], 3), address);
}

TEST_F(IrdaTest, NeverUsesTheBroadcastOrNullAddress)
{
    random_bytes = { 0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00, 0x12, 0x34, 0x56, 0x78 };

    open_dongle();
    power_on();

    auto const frames = discover();
    ASSERT_EQ(frames.size(), 1u);
    EXPECT_EQ(get_le32(frames[0], 3), 0x78563412u);
}

TEST_F(IrdaTest, EscapesReservedBytesBothWays)
{
    random_bytes = { BOF, EOF_, CE, 0x20 };

    open_dongle();
    power_on();

    uint32_t const source = 0xc1c07d20;
    auto const     frames = discover(source);

    ASSERT_EQ(frames.size(), 1u);
    EXPECT_EQ(get_le32(frames[0], 3), 0x207dc1c0u);
    EXPECT_EQ(get_le32(frames[0], 7), source);
}

TEST_F(IrdaTest, IgnoresSomeoneElsesAddress)
{
    open_dongle();
    power_on();

    EXPECT_TRUE(discover(0x01020304, 0x55555555).empty());
}

TEST_F(IrdaTest, OnlyAnswersItsSlot)
{
    open_dongle();
    power_on();

    EXPECT_TRUE(discover(0x01020304, 0xffffffff, 3).empty());
    EXPECT_TRUE(discover(0x01020304, 0xffffffff, 0xff).empty());
}

TEST_F(IrdaTest, MultiSlotRespondersUseDistinctSlots)
{
    com_ports[1].ep     = &chips[1];
    com_ports[0].device = DEV_ESI9680;
    com_ports[1].device = DEV_ESI9680;
    serial_devices_init();
    power_on(CHAR_COM_RTS, 0);
    power_on(CHAR_COM_RTS, 1);

    /* Port 0's OBEX responder uses slot 0; port 1's OBEX responder uses slot 1. */
    EXPECT_EQ(discover(0x01020304, 0xffffffff, 0, 0).size(), 1u);
    EXPECT_EQ(discover(0x01020304, 0xffffffff, 1, 0).size(), 1u);
    EXPECT_TRUE(discover(0x01020304, 0xffffffff, 2, 0).empty());
}

TEST_F(IrdaTest, IgnoresABadFcs)
{
    open_dongle();
    power_on();

    send(wrap(xid_cmd(1), 0x0001));
    drain();
    EXPECT_TRUE(rx.empty());
}

TEST_F(IrdaTest, IgnoresOtherFrames)
{
    std::vector<uint8_t> snrm = xid_cmd(1);

    open_dongle();
    power_on();

    snrm[1] = 0x93;
    send(wrap(snrm));

    auto rsp = xid_cmd(1);
    rsp[0]   = 0xfe;
    rsp[1]   = 0xbf;
    send(wrap(rsp));

    send(wrap({ 0xff, 0x3f, 0x01 }));

    drain();
    EXPECT_TRUE(rx.empty());
}

TEST_F(IrdaTest, AbortedFrameIsDropped)
{
    std::vector<uint8_t> stream = wrap(xid_cmd(1));

    open_dongle();
    power_on();

    stream.back() = CE;
    stream.push_back(EOF_);
    send(stream);
    drain();
    EXPECT_TRUE(rx.empty());
}

TEST_F(IrdaTest, NewBofAbandonsTheFrameBeforeIt)
{
    open_dongle();
    power_on();

    send({ BOF, 0x12, 0x34, CE });
    ASSERT_EQ(discover().size(), 1u);
}

TEST_F(IrdaTest, RecoversFromAnOverlongFrame)
{
    std::vector<uint8_t> flood(0x20000, 0x55);

    open_dongle();
    power_on();

    flood[0] = BOF;
    send(flood);
    send({ EOF_ });
    drain();
    EXPECT_TRUE(rx.empty());

    ASSERT_EQ(discover().size(), 1u);
}

TEST_F(IrdaTest, DeliversOneCharacterPerPeriodHoweverOftenItIsPolled)
{
    open_dongle();
    power_on();

    send(wrap(xid_cmd(1)));
    ASSERT_TRUE(timer_is_enabled(dongle_timers[0]));

    EXPECT_EQ(poll(), -1);

    tick();
    EXPECT_EQ(poll(), XBOF);
    EXPECT_EQ(poll(), -1);
    EXPECT_TRUE(timer_is_enabled(dongle_timers[0]));

    drain();
    EXPECT_FALSE(timer_is_enabled(dongle_timers[0]));
}

TEST_F(IrdaTest, KeepsItsPaceWhenTheUartPollsLate)
{
    int                  ticks = 0;
    std::vector<uint8_t> stream;

    open_dongle();
    power_on();

    send(wrap(xid_cmd(1)));
    while (timer_is_enabled(dongle_timers[0])) {
        tick();
        ticks++;
    }

    for (int i = 0; i < ticks; i++) {
        int const val = poll();
        ASSERT_GE(val, 0);
        stream.push_back(static_cast<uint8_t>(val));
    }
    EXPECT_EQ(poll(), -1);
    EXPECT_EQ(unwrap(stream).size(), 1u);
}

TEST_F(IrdaTest, UnpoweredDongleNeitherSendsNorReceives)
{
    irda_device_t listener = {};
    int           heard    = 0;

    open_dongle();

    listener.write = [](void *p, uint8_t) { ++*static_cast<int *>(p); };
    listener.priv  = &heard;
    irda_register_device(&listener);

    send(wrap(xid_cmd(1)));
    EXPECT_EQ(heard, 0);
    EXPECT_FALSE(timer_is_enabled(dongle_timers[0]));
    EXPECT_EQ(poll(), -1);

    irda_broadcast_data(&listener, 0x55);
    EXPECT_FALSE(timer_is_enabled(dongle_timers[0]));

    irda_unregister_device(&listener);
}

TEST_F(IrdaTest, LosingPowerLosesWhatWasQueued)
{
    open_dongle();
    power_on();

    send(wrap(xid_cmd(1)));
    control(0);
    EXPECT_FALSE(timer_is_enabled(dongle_timers[0]));

    power_on();
    EXPECT_FALSE(timer_is_enabled(dongle_timers[0]));
    drain();
    EXPECT_TRUE(rx.empty());
    EXPECT_EQ(poll(), -1);
}

TEST_F(IrdaTest, LosingPowerForgetsACharacterThatHadArrived)
{
    open_dongle();
    power_on();

    send(wrap(xid_cmd(1)));
    tick();
    control(0);
    power_on();
    EXPECT_EQ(poll(), -1);

    send(wrap(xid_cmd(1)));
    EXPECT_EQ(poll(), -1);
}

TEST_F(IrdaTest, SurvivesAFullQueue)
{
    open_dongle();
    power_on();

    auto const stream = wrap(xid_cmd(1));
    for (int i = 0; i < 2000; i++)
        send(stream);
    EXPECT_TRUE(timer_is_enabled(dongle_timers[0]));
}

TEST_F(IrdaTest, ResetClearsTheQueueButNotTheLines)
{
    open_dongle();
    power_on();

    send(wrap(xid_cmd(1)));
    esi9680_device.reset(priv);
    EXPECT_FALSE(timer_is_enabled(dongle_timers[0]));
    EXPECT_TRUE(lines_up());

    ASSERT_EQ(discover().size(), 1u);
}

TEST_F(IrdaTest, ResetInTheMiddleOfAFrameStartsClean)
{
    open_dongle();
    power_on();

    send({ BOF, 0x12, CE });
    ASSERT_EQ(added.size(), 2u);
    ASSERT_EQ(added[1].dev, &irda_obex_device);
    added[1].dev->reset(added[1].priv);

    std::vector<uint8_t> stream = wrap(xid_cmd(1));
    std::vector<uint8_t> body(stream.begin() + 11, stream.end());
    send(body);
    drain();
    EXPECT_TRUE(rx.empty());

    ASSERT_EQ(discover().size(), 1u);
}

TEST_F(IrdaTest, SpeedChangeKeepsDeliveryGoing)
{
    open_dongle();
    power_on();

    send(wrap(xid_cmd(1)));
    esi9680_device.speed_changed(priv);
    EXPECT_TRUE(timer_is_enabled(dongle_timers[0]));

    drain();
    esi9680_device.speed_changed(priv);
    EXPECT_FALSE(timer_is_enabled(dongle_timers[0]));
}

TEST_F(IrdaTest, PortWithoutAChipGetsNoDongle)
{
    com_ports[0].ep = nullptr;

    com_ports[0].device = DEV_ESI9680;
    serial_devices_init();

    EXPECT_TRUE(added.empty());
}

TEST_F(IrdaTest, UnpluggingClosesThePeerAndLeavesTheMedium)
{
    irda_device_t speaker  = {};
    irda_device_t listener = {};
    int           heard    = 0;

    open_dongle();
    power_on();
    send(wrap(xid_cmd(1)));
    ASSERT_TRUE(timer_running[0]);

    com_ports[0].device = 0;
    serial_devices_reset();

    EXPECT_TRUE(added.empty());
    EXPECT_EQ(chips[0].be, nullptr);
    EXPECT_FALSE(timer_running[0]);

    listener.write = [](void *p, uint8_t) { ++*static_cast<int *>(p); };
    listener.priv  = &heard;
    irda_register_device(&listener);
    irda_register_device(&speaker);
    irda_broadcast_data(&speaker, 0x55);
    EXPECT_EQ(heard, 1);
}

TEST_F(IrdaTest, CanBePluggedBackIn)
{
    open_dongle();
    power_on();

    com_ports[0].device = 0;
    serial_devices_reset();

    com_ports[0].device = DEV_ESI9680;
    serial_devices_reset();
    ASSERT_EQ(added.size(), 2u);

    power_on();
    EXPECT_EQ(discover().size(), 1u);
}

TEST_F(IrdaTest, IsHotpluggableAndConfigurable)
{
    for (const device_t *dev : { &esi9680_device, &actisys_ir220l_device,
                                 &actisys_ir220l_plus_device, &tekram_ir210b_device, &hpsir_device }) {
        EXPECT_EQ(dev->flags & DEVICE_HOTPLUG, static_cast<uint32_t>(DEVICE_HOTPLUG));
        EXPECT_NE(dev->flags & DEVICE_COM, 0u);
        ASSERT_EQ(dev->config, irda_dongle_config);
    }
}

TEST_F(IrdaTest, PeerDisabledSpawnsNoObexResponder)
{
    cfg_peer = 0;
    open_dongle();
    power_on();

    ASSERT_EQ(added.size(), 1u);
    EXPECT_EQ(added[0].dev, &esi9680_device);
    EXPECT_TRUE(discover().empty());
}

TEST_F(IrdaTest, TwoDonglesCommunicateDirectly)
{
    cfg_peer            = 0;
    com_ports[1].ep     = &chips[1];
    com_ports[0].device = DEV_ESI9680;
    com_ports[1].device = DEV_ESI9680;
    serial_devices_init();
    ASSERT_EQ(added.size(), 2u);

    power_on(CHAR_COM_RTS, 0);
    power_on(CHAR_COM_RTS, 1);

    send({ 0xde, 0xad, 0xbe, 0xef }, 0);
    rx.clear();
    drain(100, 1);
    EXPECT_EQ(rx, (std::vector<uint8_t> { 0xde, 0xad, 0xbe, 0xef }));
}

/* --- Additional dongle hardware tests --- */

TEST_F(IrdaTest, ActisysIr220lCyclesFourSpeedsAndExcludes38400)
{
    open_dongle(DEV_ACTISYS_220L);

    control(CHAR_COM_RTS); /* Reset */
    EXPECT_FALSE(lines_up());
    control(CHAR_COM_DTR | CHAR_COM_RTS); /* 9600 */
    EXPECT_TRUE(lines_up());
    ASSERT_EQ(discover().size(), 1u);
    EXPECT_NEAR(timer_periods[0], PERIOD_9600, 0.001);

    const double expected[] = { PERIOD_19200, PERIOD_57600, PERIOD_115200, PERIOD_9600 };
    for (double period : expected) {
        control(CHAR_COM_DTR);
        EXPECT_FALSE(lines_up());
        control(CHAR_COM_DTR | CHAR_COM_RTS);
        EXPECT_TRUE(lines_up());
        ASSERT_EQ(discover().size(), 1u);
        EXPECT_NEAR(timer_periods[0], period, 0.001);
    }

    /* Offers only 38400 -> IR-220L cannot do 38400, falls back to 9600. */
    auto const ua_38400 = connect_lap({ 0x01, 0x01, IRDA_BAUD_38400 });
    ASSERT_EQ(ua_38400.size(), 1u);
    EXPECT_EQ(negotiated_baud_bit(ua_38400[0]), IRDA_BAUD_9600);

    /* Offers 57600 -> IR-220L supports 57600. */
    auto const ua_57600 = connect_lap({ 0x01, 0x01, IRDA_BAUD_57600 });
    ASSERT_EQ(ua_57600.size(), 1u);
    EXPECT_EQ(negotiated_baud_bit(ua_57600[0]), IRDA_BAUD_57600);
}

TEST_F(IrdaTest, ActisysIr220lPlusCyclesFiveSpeedsIncluding38400)
{
    open_dongle(DEV_ACTISYS_220L_PLUS);

    control(CHAR_COM_RTS);
    control(CHAR_COM_DTR | CHAR_COM_RTS); /* 9600 */
    const double expected[] = { PERIOD_19200, PERIOD_57600, PERIOD_115200, PERIOD_38400, PERIOD_9600 };
    for (double period : expected) {
        control(CHAR_COM_DTR);
        control(CHAR_COM_DTR | CHAR_COM_RTS);
        ASSERT_EQ(discover().size(), 1u);
        EXPECT_NEAR(timer_periods[0], period, 0.001);
    }

    auto const ua = connect_lap({ 0x01, 0x01, IRDA_BAUD_38400 });
    ASSERT_EQ(ua.size(), 1u);
    EXPECT_EQ(negotiated_baud_bit(ua[0]), IRDA_BAUD_38400);
}

TEST_F(IrdaTest, TekramIr210bSelectsSpeedByCommandByte)
{
    struct {
        uint8_t cmd;
        double  period;
    } const cmds[] = {
        { 0x10, PERIOD_115200 },
        { 0x11, PERIOD_57600 },
        { 0x12, PERIOD_38400 },
        { 0x13, PERIOD_19200 },
        { 0x14, PERIOD_9600 },
        { 0x18, PERIOD_2400 },
    };

    irda_device_t listener = {};
    int           heard    = 0;

    open_dongle(DEV_TEKRAM_210B);
    listener.write = [](void *p, uint8_t) { ++*static_cast<int *>(p); };
    listener.priv  = &heard;
    irda_register_device(&listener);

    for (const auto &c : cmds) {
        heard = 0;
        control(CHAR_COM_DTR); /* Command mode */
        EXPECT_FALSE(lines_up());
        send({ c.cmd });
        EXPECT_EQ(heard, 0); /* Command byte must not leak to IR medium */

        control(CHAR_COM_DTR | CHAR_COM_RTS);
        EXPECT_TRUE(lines_up());
        ASSERT_EQ(discover().size(), 1u);
        EXPECT_NEAR(timer_periods[0], c.period, 0.001);
    }

    auto const ua = connect_lap({ 0x01, 0x01, IRDA_BAUD_57600 });
    ASSERT_EQ(ua.size(), 1u);
    EXPECT_EQ(negotiated_baud_bit(ua[0]), IRDA_BAUD_57600);

    irda_unregister_device(&listener);
}

TEST_F(IrdaTest, GenericHpsirFollowsUartBaudRate)
{
    open_dongle(DEV_HPSIR);
    EXPECT_TRUE(lines_up());

    chips[0].be->set_format(chips[0].be->priv, 2400, 8, 0, 1);
    ASSERT_EQ(discover().size(), 1u);
    EXPECT_NEAR(timer_periods[0], PERIOD_2400, 0.001);

    chips[0].be->set_format(chips[0].be->priv, 38400, 8, 0, 1);
    ASSERT_EQ(discover().size(), 1u);
    EXPECT_NEAR(timer_periods[0], PERIOD_38400, 0.001);

    chips[0].be->set_format(chips[0].be->priv, 230400, 8, 0, 1);
    ASSERT_EQ(discover().size(), 1u);
    EXPECT_NEAR(timer_periods[0], PERIOD_115200, 0.001);

    auto const ua = connect_lap({ 0x01, 0x01, IRDA_BAUD_2400 });
    ASSERT_EQ(ua.size(), 1u);
    EXPECT_EQ(negotiated_baud_bit(ua[0]), IRDA_BAUD_2400);
}

/* --- IrLAP tests --- */

TEST_F(IrdaTest, SnrmNegotiatesParametersAndEntersNrm)
{
    open_dongle();
    power_on();

    auto const frames = connect_lap({ 0x01, 0x01, 0x3e, 0x83, 0x01, 0x10, 0x84, 0x01, 0x04, 0x85, 0x01, 0x20, 0x08, 0x01, 0x04 });
    ASSERT_EQ(frames.size(), 1u);

    auto const &ua = frames[0];
    ASSERT_GE(ua.size(), 10u);
    EXPECT_EQ(ua[0], 0xfe);
    EXPECT_EQ(ua[1], 0x73);
    EXPECT_EQ(get_le32(ua, 2), peer_addr);
    EXPECT_EQ(get_le32(ua, 6), 0x01020304u);

    ASSERT_GE(rx.size(), 11u);
    for (int i = 0; i < 10; i++)
        EXPECT_EQ(rx[i], XBOF);
    EXPECT_EQ(rx[10], BOF);

    EXPECT_EQ(negotiated_baud_bit(ua), IRDA_BAUD_115200);
    EXPECT_TRUE(disc_timer_running[0]);
    EXPECT_NEAR(disc_timer_periods[0], 12000000.0, 1.0);

    auto const rr = poll_rr();
    ASSERT_EQ(rr.size(), 1u);
    EXPECT_EQ(rr[0][0], CADDR_CONN);
    EXPECT_EQ(rr[0][1], 0x11);
    ASSERT_GE(rx.size(), 3u);
    EXPECT_EQ(rx[0], XBOF);
    EXPECT_EQ(rx[1], XBOF);
    EXPECT_EQ(rx[2], BOF);
}

TEST_F(IrdaTest, LinkDisconnectTimerReturnsToNdm)
{
    open_dongle();
    power_on();

    ASSERT_EQ(connect_lap({ 0x08, 0x01, 0x01 }).size(), 1u); /* 3 seconds */
    ASSERT_TRUE(disc_timer_running[0]);
    EXPECT_NEAR(disc_timer_periods[0], 3000000.0, 1.0);

    /* Fire the disconnect timer -> link drops back to NDM. */
    timer_disable(obex_disc_timers[0]);
    obex_disc_timers[0]->callback(obex_disc_timers[0]->priv);
    EXPECT_FALSE(disc_timer_running[0]);
    EXPECT_EQ(discover().size(), 1u);
}

TEST_F(IrdaTest, SnrmAdvertisesOnlySupportedEsi9680Bauds)
{
    open_dongle();
    power_on();

    auto const frames = connect_lap({ 0x01, 0x01, 0x18 });
    ASSERT_EQ(frames.size(), 1u);
    EXPECT_EQ(negotiated_baud_bit(frames[0]), IRDA_BAUD_9600);
}

TEST_F(IrdaTest, SnrmRejectsWrongAddressOrInvalidConnAddr)
{
    open_dongle();
    power_on();

    EXPECT_TRUE(transact(snrm_cmd(0x01020304, 0x99999999, CADDR_CONN)).empty());
    EXPECT_TRUE(transact(snrm_cmd(0x01020304, peer_addr, 0x00)).empty());
    EXPECT_TRUE(transact(snrm_cmd(0x01020304, peer_addr, 0xfe)).empty());
}

TEST_F(IrdaTest, DiscInNdmRepliesWithDm)
{
    open_dongle();
    power_on();

    auto const frames = transact({ 0xff, 0x53 });
    ASSERT_EQ(frames.size(), 1u);
    EXPECT_EQ(frames[0], (std::vector<uint8_t> { 0xfe, 0x1f }));
}

TEST_F(IrdaTest, DiscInNrmRepliesWithUaAndReturnsToNdm)
{
    open_dongle();
    power_on();

    ASSERT_EQ(connect_lap().size(), 1u);
    auto const frames = transact({ CADDR_CONN | 0x01, 0x53 });
    ASSERT_EQ(frames.size(), 1u);
    EXPECT_EQ(frames[0], (std::vector<uint8_t> { CADDR_CONN, 0x73 }));
    EXPECT_FALSE(disc_timer_running[0]);
    EXPECT_EQ(discover().size(), 1u);
}

TEST_F(IrdaTest, TestAndUiFramesHandledCleanly)
{
    open_dongle();
    power_on();

    std::vector<uint8_t> cmd = { 0xff, 0xf3 };
    put_le32(cmd, 0x11223344);
    put_le32(cmd, peer_addr);
    cmd.push_back('O');
    cmd.push_back('K');

    auto const frames = transact(cmd);
    ASSERT_EQ(frames.size(), 1u);
    EXPECT_EQ(frames[0][0], 0xfe);
    EXPECT_EQ(frames[0][1], 0xf3);
    EXPECT_EQ(get_le32(frames[0], 2), peer_addr);
    EXPECT_EQ(get_le32(frames[0], 6), 0x11223344u);
    EXPECT_EQ(frames[0][10], 'O');
    EXPECT_EQ(frames[0][11], 'K');

    /* UI frame in NDM is ignored; in NRM with poll bit it replies RR and keeps link. */
    EXPECT_TRUE(transact({ 0xff, 0x13, 0xaa }).empty());
    ASSERT_EQ(connect_lap().size(), 1u);
    auto const ui_rsp = transact({ CADDR_CONN | 0x01, 0x13, 0xaa });
    ASSERT_EQ(ui_rsp.size(), 1u);
    EXPECT_EQ(ui_rsp[0], (std::vector<uint8_t> { CADDR_CONN, 0x11 }));
}

TEST_F(IrdaTest, OutOfOrderIframeTriggersRejAndRecovers)
{
    open_dongle();
    power_on();
    ASSERT_EQ(connect_lap().size(), 1u);

    auto const rej = transact(i_frame(CADDR_CONN, 0, 2, true, { 0x80, 0x20, 0x01, 0x00 }));
    ASSERT_EQ(rej.size(), 1u);
    EXPECT_EQ(rej[0], (std::vector<uint8_t> { CADDR_CONN, 0x19 }));

    auto const ok = send_i({ 0x80, 0x20, 0x01, 0x00 });
    ASSERT_EQ(ok.size(), 1u);
    EXPECT_EQ(ok[0][4], 0x81);
}

TEST_F(IrdaTest, RnrHoldsQueuedIframesUntilRr)
{
    open_dongle();
    power_on();
    ASSERT_EQ(connect_lap().size(), 1u);

    auto const empty = send_i({ 0x80, 0x20, 0x01, 0x00 }, false);
    EXPECT_TRUE(empty.empty());

    auto const rnr_rsp = poll_rr(0x05);
    ASSERT_EQ(rnr_rsp.size(), 1u);
    EXPECT_EQ(rnr_rsp[0][1] & 0x0f, 0x01);

    auto const rr_rsp = poll_rr(0x01);
    ASSERT_EQ(rr_rsp.size(), 1u);
    EXPECT_EQ(rr_rsp[0][4], 0x81);
}

TEST_F(IrdaTest, RejAndSrejRetransmitUnackedIframe)
{
    open_dongle();
    power_on();
    ASSERT_EQ(connect_lap().size(), 1u);

    auto const first = send_i({ 0x80, 0x20, 0x01, 0x00 });
    ASSERT_EQ(first.size(), 1u);
    const uint8_t saved_vr = tx_vr;
    tx_vr = 0;
    auto const retx_rej = transact(s_frame(CADDR_CONN, 0, 0x09, true));
    ASSERT_EQ(retx_rej.size(), 1u);
    EXPECT_EQ(retx_rej[0], first[0]);

    auto const retx_srej = transact(s_frame(CADDR_CONN, 0, 0x0d, true));
    ASSERT_EQ(retx_srej.size(), 1u);
    EXPECT_EQ(retx_srej[0], first[0]);
    tx_vr = saved_vr;
}

/* --- IrLMP, LM-IAS, TinyTP tests --- */

TEST_F(IrdaTest, LmpRejectsUnknownLsapAndHandlesAccessMode)
{
    open_dongle();
    power_on();
    ASSERT_EQ(connect_lap().size(), 1u);

    auto const rej = send_i({ 0x80 | 0x33, 0x15, 0x01, 0x00 });
    ASSERT_EQ(rej.size(), 1u);
    EXPECT_EQ(rej[0][2], 0x80 | 0x15);
    EXPECT_EQ(rej[0][3], 0x33);
    EXPECT_EQ(rej[0][4], 0x02);
    EXPECT_EQ(rej[0][5], 0x03);

    auto const am = send_i({ 0x80 | 0x00, 0x15, 0x03, 0x00, 0x00 });
    ASSERT_EQ(am.size(), 1u);
    EXPECT_EQ(am[0][4], 0x83);
    EXPECT_EQ(am[0][5], 0x00);
    EXPECT_EQ(am[0][6], 0x00);
    EXPECT_EQ(am[0][7], 0x00);
}

TEST_F(IrdaTest, IasSupportsInfoBaseObjectsGetValueAndGetValueByClass)
{
    open_dongle();
    power_on();
    ASSERT_EQ(connect_lap().size(), 1u);

    auto const cnf = send_i({ 0x80 | 0x00, 0x20, 0x01, 0x00 });
    ASSERT_EQ(cnf.size(), 1u);
    EXPECT_EQ(cnf[0][4], 0x81);

    /* GetInfoBaseDetails (0x01) */
    auto const info = send_i({ 0x00, 0x20, 0x81 });
    ASSERT_EQ(info.size(), 1u);
    EXPECT_EQ(info[0][4], 0x81);
    EXPECT_EQ(info[0][5], 0x00);
    EXPECT_EQ(info[0][6], 0x01);

    /* GetObjects (0x02) listing all 3 classes */
    auto const objs = send_i({ 0x00, 0x20, 0x82, 0x00 });
    ASSERT_EQ(objs.size(), 1u);
    EXPECT_EQ(objs[0][4], 0x82);
    EXPECT_EQ(objs[0][5], 0x00);
    EXPECT_EQ(get_be16(objs[0], 6), 3u);

    /* GetValue (0x03) on object 2 ("OBEX"), attr "IrDA:TinyTP:LsapSel" */
    std::vector<uint8_t> gv = { 0x00, 0x20, 0x83, 0x00, 0x02 };
    const std::string    at = "IrDA:TinyTP:LsapSel";
    gv.push_back(static_cast<uint8_t>(at.size()));
    gv.insert(gv.end(), at.begin(), at.end());
    auto const gvr = send_i(gv);
    ASSERT_EQ(gvr.size(), 1u);
    EXPECT_EQ(gvr[0][4], 0x83);
    EXPECT_EQ(gvr[0][5], 0x00);
    EXPECT_EQ(gvr[0][6], 0x01);
    EXPECT_EQ(get_be32(gvr[0], 7), 4u);

    /* GetValueByClass (0x04) */
    auto const name = send_i(ias_gvc_req(0x20, "Device", "DeviceName"));
    ASSERT_EQ(name.size(), 1u);
    EXPECT_EQ(std::string(name[0].begin() + 13, name[0].end()), "IrDA OBEX");

    auto const supp = send_i(ias_gvc_req(0x20, "Device", "IrLMPSupport"));
    ASSERT_EQ(supp.size(), 1u);
    EXPECT_EQ(supp[0][10], 0x02);
    EXPECT_EQ(get_be16(supp[0], 11), 3u);

    auto const obex = send_i(ias_gvc_req(0x20, "OBEX", "IrDA:TinyTP:LsapSel"));
    ASSERT_EQ(obex.size(), 1u);
    EXPECT_EQ(get_be32(obex[0], 11), 4u);

    auto const xfer = send_i(ias_gvc_req(0x20, "OBEX:IrXfer", "IrDA:TinyTP:LsapSel"));
    ASSERT_EQ(xfer.size(), 1u);
    EXPECT_EQ(get_be32(xfer[0], 11), 4u);

    /* Errors: no class, no attribute, unsupported opcode */
    EXPECT_EQ(send_i(ias_gvc_req(0x20, "Missing", "Attr"))[0][5], 0x01);
    EXPECT_EQ(send_i(ias_gvc_req(0x20, "OBEX", "Missing"))[0][5], 0x02);
    EXPECT_EQ(send_i({ 0x00, 0x20, 0x85 })[0][5], 0xff);
}

TEST_F(IrdaTest, TinyTpReassemblesFragmentedSduAndHoldsForCredit)
{
    open_dongle();
    power_on();
    ASSERT_EQ(connect_lap().size(), 1u);
    connect_obex_ttp(0x10, 0);

    std::vector<uint8_t> conn_pkt = { 0x80, 0x00, 0x07, 0x10, 0x00, 0x10, 0x00 };
    std::vector<uint8_t> f1       = { 0x04, 0x10, 0x80 };
    f1.insert(f1.end(), conn_pkt.begin(), conn_pkt.begin() + 3);
    auto const r1 = send_i(f1);
    ASSERT_EQ(r1.size(), 1u);
    EXPECT_EQ(r1[0][4], 0x01);

    std::vector<uint8_t> f2 = { 0x04, 0x10, 0x00 };
    f2.insert(f2.end(), conn_pkt.begin() + 3, conn_pkt.end());
    auto const r2 = send_i(f2);
    ASSERT_EQ(r2.size(), 1u);
    EXPECT_EQ(r2[0][4], 0x01);

    auto const r3 = send_i({ 0x04, 0x10, 0x01 });
    ASSERT_EQ(r3.size(), 1u);
    EXPECT_EQ(r3[0][5], 0xa0);
    EXPECT_EQ(get_be16(r3[0], 6), 7u);
}

/* --- OBEX server tests --- */

TEST_F(IrdaTest, ObexConnectPutGetSetPathAndFolderListing)
{
    auto const dir = make_temp_dir();
    std::filesystem::create_directories(dir / "sub");
    write_file_contents(dir / "a&b.txt", "alpha");
    write_file_contents(dir / "sub" / "nested.txt", std::string(400, 'Z'));
    cfg_inbox_dir = dir.string();

    open_dongle();
    power_on();
    ASSERT_EQ(connect_lap().size(), 1u);
    connect_obex_ttp();

    /* CONNECT with Folder Browsing Target UUID returns Connection-Id + WHO. */
    std::vector<uint8_t> fb_uuid = {
        0xf9, 0xec, 0x7b, 0xc4, 0x95, 0x3c, 0x11, 0xd2,
        0x98, 0x4e, 0x52, 0x54, 0x00, 0xdc, 0x9e, 0x09
    };
    std::vector<uint8_t> cbody = { 0x10, 0x00, 0x01, 0x00 }; /* max pkt = 256 */
    auto                 tgt   = obex_bytes_hdr(0x46, fb_uuid);
    cbody.insert(cbody.end(), tgt.begin(), tgt.end());

    auto const crsp = send_obex(obex_pkt(0x80, cbody));
    ASSERT_GE(crsp.size(), 15u + fb_uuid.size());
    EXPECT_EQ(crsp[0], 0xa0);
    EXPECT_EQ(crsp[7], 0xcb); /* Connection-Id */
    EXPECT_EQ(get_be32(crsp, 8), 1u);
    EXPECT_EQ(crsp[12], 0x4a); /* WHO */
    EXPECT_EQ(std::vector<uint8_t>(crsp.begin() + 15, crsp.end()), fb_uuid);

    /* GET folder listing verifies XML escaping and <folder> entry. */
    auto const fl = send_obex(obex_pkt(0x83, obex_type_hdr("x-obex/folder-listing")));
    ASSERT_GE(fl.size(), 3u);
    EXPECT_EQ(fl[0], 0xa0);
    std::string fl_xml(fl.begin(), fl.end());
    EXPECT_NE(fl_xml.find("<folder name=\"sub\"/>"), std::string::npos);
    EXPECT_NE(fl_xml.find("<file name=\"a&amp;b.txt\" size=\"5\"/>"), std::string::npos);

    /* SETPATH refuses traversal and missing dirs, succeeds into "sub". */
    EXPECT_EQ(send_obex(obex_pkt(0x85, std::vector<uint8_t> { 0x02, 0x00, 0x01, 0x00, 0x09, 0x00, '.', 0x00, '.', 0x00, 0x00 })),
              (std::vector<uint8_t> { 0xc3, 0x00, 0x03 }));
    auto miss_dir = std::vector<uint8_t> { 0x02, 0x00 };
    auto mnh      = obex_name_hdr("nope");
    miss_dir.insert(miss_dir.end(), mnh.begin(), mnh.end());
    EXPECT_EQ(send_obex(obex_pkt(0x85, miss_dir)), (std::vector<uint8_t> { 0xc4, 0x00, 0x03 }));

    auto enter_sub = std::vector<uint8_t> { 0x02, 0x00 };
    auto snh       = obex_name_hdr("sub");
    enter_sub.insert(enter_sub.end(), snh.begin(), snh.end());
    EXPECT_EQ(send_obex(obex_pkt(0x85, enter_sub)), (std::vector<uint8_t> { 0xa0, 0x00, 0x03 }));

    /* Multi-chunk GET of nested.txt (400 bytes with peer max pkt = 256). */
    auto const g1 = send_obex(obex_pkt(0x83, obex_name_hdr("nested.txt")));
    ASSERT_GE(g1.size(), 11u);
    EXPECT_EQ(g1[0], 0x90); /* Continue */
    EXPECT_EQ(g1[3], 0xc3); /* Length */
    EXPECT_EQ(get_be32(g1, 4), 400u);
    EXPECT_EQ(g1[8], 0x48); /* Body */
    std::string collected(g1.begin() + 11, g1.end());

    auto const g2 = send_obex(obex_pkt(0x83, {}));
    ASSERT_GE(g2.size(), 6u);
    EXPECT_EQ(g2[0], 0xa0); /* Success */
    EXPECT_EQ(g2[3], 0x49); /* End-of-Body */
    collected.append(g2.begin() + 6, g2.end());
    EXPECT_EQ(collected, std::string(400, 'Z'));

    /* PUT inside "sub". */
    auto put_sub = obex_name_hdr("in_sub.txt");
    auto bsub    = obex_bytes_hdr(0x49, { 'o', 'k' });
    put_sub.insert(put_sub.end(), bsub.begin(), bsub.end());
    EXPECT_EQ(send_obex(obex_pkt(0x82, put_sub)), (std::vector<uint8_t> { 0xa0, 0x00, 0x03 }));
    EXPECT_EQ(read_file_contents(dir / "sub" / "in_sub.txt"), "ok");

    /* Backup SETPATH twice stays clamped at root. */
    EXPECT_EQ(send_obex(obex_pkt(0x85, { 0x03, 0x00 })), (std::vector<uint8_t> { 0xa0, 0x00, 0x03 }));
    EXPECT_EQ(send_obex(obex_pkt(0x85, { 0x03, 0x00 })), (std::vector<uint8_t> { 0xa0, 0x00, 0x03 }));

    /* GET refuses traversal and missing file. */
    EXPECT_EQ(send_obex(obex_pkt(0x83, obex_name_hdr("../etc/passwd"))),
              (std::vector<uint8_t> { 0xc3, 0x00, 0x03 }));
    EXPECT_EQ(send_obex(obex_pkt(0x83, obex_name_hdr("missing.txt"))),
              (std::vector<uint8_t> { 0xc4, 0x00, 0x03 }));

    /* Multi-chunk PUT with duplicate/traversal sanitization at root. */
    auto p1 = obex_name_hdr("../../x\\hello.txt");
    auto b1 = obex_bytes_hdr(0x48, { 'H', 'e', 'l', 'l', 'o' });
    p1.insert(p1.end(), b1.begin(), b1.end());
    EXPECT_EQ(send_obex(obex_pkt(0x02, p1)), (std::vector<uint8_t> { 0x90, 0x00, 0x03 }));
    EXPECT_EQ(send_obex(obex_pkt(0x82, obex_bytes_hdr(0x49, { '!' }))),
              (std::vector<uint8_t> { 0xa0, 0x00, 0x03 }));
    EXPECT_EQ(read_file_contents(dir / "hello.txt"), "Hello!");

    auto p2 = obex_name_hdr("hello.txt");
    auto b2 = obex_bytes_hdr(0x49, { '2' });
    p2.insert(p2.end(), b2.begin(), b2.end());
    EXPECT_EQ(send_obex(obex_pkt(0x82, p2)), (std::vector<uint8_t> { 0xa0, 0x00, 0x03 }));
    EXPECT_EQ(read_file_contents(dir / "hello_1.txt"), "2");

    /* DISCONNECT. */
    EXPECT_EQ(send_obex(obex_pkt(0x81, {})), (std::vector<uint8_t> { 0xa0, 0x00, 0x03 }));
}

TEST_F(IrdaTest, ObexWithoutInboxReturnsNotImplementedForGetAndSetPath)
{
    open_dongle();
    power_on();
    ASSERT_EQ(connect_lap().size(), 1u);
    connect_obex_ttp();
    EXPECT_EQ(send_obex(obex_pkt(0x80, { 0x10, 0x00, 0x10, 0x00 }))[0], 0xa0);
    EXPECT_EQ(send_obex(obex_pkt(0x83, {})), (std::vector<uint8_t> { 0xd1, 0x00, 0x03 }));
    EXPECT_EQ(send_obex(obex_pkt(0x85, { 0x02, 0x00 })), (std::vector<uint8_t> { 0xd1, 0x00, 0x03 }));
    EXPECT_EQ(send_obex(obex_pkt(0x82, obex_name_hdr("x.txt"))), (std::vector<uint8_t> { 0xc3, 0x00, 0x03 }));
}

TEST_F(IrdaTest, ObexRejectsMalformedPacketsAndPreConnectOps)
{
    open_dongle();
    power_on();
    ASSERT_EQ(connect_lap().size(), 1u);
    connect_obex_ttp();

    EXPECT_EQ(send_obex({ 0x82 }), (std::vector<uint8_t> { 0xc0, 0x00, 0x03 }));
    EXPECT_EQ(send_obex({ 0x80, 0x00, 0x20, 0x10, 0x00, 0x04, 0x00 }),
              (std::vector<uint8_t> { 0xc0, 0x00, 0x03 }));
    EXPECT_EQ(send_obex(obex_pkt(0x82, obex_bytes_hdr(0x49, { 'x' }))),
              (std::vector<uint8_t> { 0xc0, 0x00, 0x03 }));
}

/* --- Medium tests --- */

TEST(IrdaMedium, UnregisterKeepsTheRest)
{
    irda_device_t devs[3]  = {};
    int           heard[3] = {};
    irda_device_t speaker  = {};

    irda_reset();
    for (int i = 0; i < 3; i++) {
        devs[i].write = [](void *p, uint8_t) { ++*static_cast<int *>(p); };
        devs[i].priv  = &heard[i];
        irda_register_device(&devs[i]);
    }

    irda_unregister_device(&devs[1]);
    irda_broadcast_data(&speaker, 0x55);

    EXPECT_EQ(heard[0], 1);
    EXPECT_EQ(heard[1], 0);
    EXPECT_EQ(heard[2], 1);
    irda_reset();
}

TEST(IrdaMedium, RefusesMoreDevicesThanItHolds)
{
    std::vector<irda_device_t> devs(300);
    irda_device_t              speaker = {};
    int                        heard   = 0;

    irda_reset();
    for (auto &dev : devs) {
        dev.write = [](void *p, uint8_t) { ++*static_cast<int *>(p); };
        dev.priv  = &heard;
        irda_register_device(&dev);
    }

    irda_broadcast_data(&speaker, 0x55);
    EXPECT_EQ(heard, 256);
    irda_reset();
}

TEST(IrdaMedium, DoesNotEchoToTheSender)
{
    irda_device_t dev   = {};
    int           heard = 0;

    irda_reset();
    dev.write = [](void *p, uint8_t) { ++*static_cast<int *>(p); };
    dev.priv  = &heard;
    irda_register_device(&dev);

    irda_broadcast_data(&dev, 0x55);
    EXPECT_EQ(heard, 0);
    irda_reset();
}

TEST(IrdaMedium, IgnoresNullAndDuplicateRegistrations)
{
    irda_device_t dev     = {};
    irda_device_t speaker = {};
    int           heard   = 0;

    irda_reset();
    irda_register_device(nullptr);
    irda_unregister_device(nullptr);

    dev.write = [](void *p, uint8_t) { ++*static_cast<int *>(p); };
    dev.priv  = &heard;
    irda_register_device(&dev);
    irda_register_device(&dev);

    irda_broadcast_data(&speaker, 0x55);
    EXPECT_EQ(heard, 1);
    irda_reset();
}

TEST(IrdaMedium, AllowsUnregisterDuringBroadcast)
{
    struct ctx_t {
        irda_device_t *self;
        int            heard;
    };

    irda_device_t devs[2] = {};
    irda_device_t speaker = {};
    ctx_t         ctxs[2] = { { &devs[0], 0 }, { &devs[1], 0 } };

    irda_reset();
    devs[0].write = [](void *p, uint8_t) {
        auto *c = static_cast<ctx_t *>(p);
        c->heard++;
        irda_unregister_device(c->self);
    };
    devs[0].priv = &ctxs[0];

    devs[1].write = [](void *p, uint8_t) {
        static_cast<ctx_t *>(p)->heard++;
    };
    devs[1].priv = &ctxs[1];

    irda_register_device(&devs[0]);
    irda_register_device(&devs[1]);

    irda_broadcast_data(&speaker, 0x55);
    EXPECT_EQ(ctxs[0].heard, 1);
    EXPECT_EQ(ctxs[1].heard, 1);

    irda_broadcast_data(&speaker, 0x55);
    EXPECT_EQ(ctxs[0].heard, 1);
    EXPECT_EQ(ctxs[1].heard, 2);
    irda_reset();
}

TEST(IrdaMedium, IntersectsDeclaredBaudMasks)
{
    irda_device_t a = {};
    irda_device_t b = {};
    irda_device_t c = {};

    irda_reset();
    a.baud_mask = IRDA_BAUD_9600 | IRDA_BAUD_19200 | IRDA_BAUD_115200;
    b.baud_mask = IRDA_BAUD_9600 | IRDA_BAUD_19200 | IRDA_BAUD_57600 | IRDA_BAUD_115200;
    c.baud_mask = 0;

    irda_register_device(&a);
    irda_register_device(&b);
    irda_register_device(&c);

    EXPECT_EQ(irda_get_baud_mask(&c), IRDA_BAUD_9600 | IRDA_BAUD_19200 | IRDA_BAUD_115200);
    EXPECT_EQ(irda_get_baud_mask(&a), IRDA_BAUD_9600 | IRDA_BAUD_19200 | IRDA_BAUD_57600 | IRDA_BAUD_115200);
    irda_reset();
}

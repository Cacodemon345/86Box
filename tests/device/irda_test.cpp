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

// The ESI-9680 dongle and the IrDA OBEX device, tested through the real serial
// host layer and chardev backend. Only the UART is mocked, as chips owning
// endpoints in com_ports[]. Frames are built and decoded here independently of
// the device code.

namespace {

constexpr uint8_t BOF  = 0xc0;
constexpr uint8_t EOF_ = 0xc1;
constexpr uint8_t CE   = 0x7d;
constexpr uint8_t XBOF = 0xff;

constexpr double PERIOD_9600   = 1000000.0 / 960.0;
constexpr double PERIOD_19200  = 1000000.0 / 1920.0;
constexpr double PERIOD_115200 = 1000000.0 / 11520.0;

constexpr uint8_t CADDR_CONN = 0x12;

serial_endpoint_t chips[2];

pc_timer_t          *dongle_timers[2];
int                  timer_count;
double               timer_periods[2];
bool                 timer_running[2];
std::vector<uint8_t> random_bytes;
size_t               random_pos;
char_port_t         *active_port;
int                  cfg_peer;
std::string          cfg_inbox_dir;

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
    std::vector<uint8_t> h = { 0x01 };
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

/* The frames in a received stream, without their FCS; bad ones are not returned. */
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

int
timer_index(pc_timer_t *timer)
{
    for (int i = 0; i < timer_count; i++) {
        if (dongle_timers[i] == timer)
            return i;
    }
    return -1;
}

std::string
read_file_contents(const std::filesystem::path &path)
{
    std::ifstream ifs(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(ifs), std::istreambuf_iterator<char>());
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
    const int idx = timer_index(timer);
    if (idx >= 0)
        timer_running[idx] = false;
}

void
timer_add(pc_timer_t *timer, void (*callback)(void *priv), void *priv, int)
{
    memset(timer, 0, sizeof(*timer));
    timer->callback = callback;
    timer->priv     = priv;
    const int idx   = (current_inst > 0) ? (current_inst - 1) : 0;
    if (idx < 2) {
        dongle_timers[idx] = timer;
        if (idx >= timer_count)
            timer_count = idx + 1;
    }
}

void
timer_on_auto(pc_timer_t *timer, double period)
{
    const int idx = timer_index(timer);
    if (idx >= 0) {
        timer_periods[idx] = period;
        timer_running[idx] = true;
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

    /* As the real one, the slot is taken before the device's init runs. */
    added.push_back({ dev, nullptr, inst });

    current_inst = inst;
    void *priv   = dev->init(dev);
    current_inst = saved;

    added[slot].priv = priv;
    return priv;
}

/* As the real one: the newest first, and only what matches the flags. */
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
const device_t *char_get_device(int id) { return id ? &esi9680_device : nullptr; }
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
        dongle_timers[0] = nullptr;
        dongle_timers[1] = nullptr;
        timer_count      = 0;
        timer_periods[0] = 0.0;
        timer_periods[1] = 0.0;
        timer_running[0] = false;
        timer_running[1] = false;
        random_bytes     = { 0x11, 0x22, 0x33, 0x44 };
        random_pos       = 0;
        cfg_peer         = 1;
        cfg_inbox_dir.clear();
        added.clear();
        rx.clear();
        tx_ns = 0;
        tx_vr = 0;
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

    void open_dongle(int port = 0)
    {
        com_ports[port].device = 1;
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

    void drain(int max = 4000, int idx = 0)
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
        drain(8000, port);
        return unwrap(rx);
    }

    std::vector<std::vector<uint8_t>> discover(uint32_t source = 0x01020304,
                                               uint32_t dest = 0xffffffff, uint8_t slot = 0)
    {
        return transact(xid_cmd(source, dest, slot));
    }

    std::vector<std::vector<uint8_t>> connect_lap(const std::vector<uint8_t> &params = { 0x01, 0x01, 0x3e, 0x83, 0x01, 0x3f, 0x84, 0x01, 0x7f, 0x85, 0x01, 0x80 })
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

    std::vector<uint8_t> send_obex(const std::vector<uint8_t> &pkt, uint8_t slsap = 0x10, uint8_t credit = 2)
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

    void                 *priv      = nullptr;
    uint32_t              peer_addr = 0x44332211u;
    uint8_t               tx_ns     = 0;
    uint8_t               tx_vr     = 0;
    std::vector<uint8_t>  rx;
    std::filesystem::path temp_dir;
};

/* --- Existing ESI-9680 & SIR framing/discovery tests --- */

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

    com_ports[0].device = 1;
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

    com_ports[0].device = 1;
    serial_devices_reset();
    ASSERT_EQ(added.size(), 2u);

    power_on();
    EXPECT_EQ(discover().size(), 1u);
}

TEST_F(IrdaTest, IsHotpluggableAndConfigurable)
{
    EXPECT_EQ(esi9680_device.flags & DEVICE_HOTPLUG, static_cast<uint32_t>(DEVICE_HOTPLUG));
    EXPECT_NE(esi9680_device.flags & DEVICE_COM, 0u);
    ASSERT_NE(esi9680_device.config, nullptr);
    EXPECT_STREQ(esi9680_device.config[0].name, "peer");
    EXPECT_EQ(esi9680_device.config[0].default_int, 1);
    EXPECT_STREQ(esi9680_device.config[1].name, "inbox_dir");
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
    cfg_peer        = 0;
    com_ports[1].ep = &chips[1];
    com_ports[0].device = 1;
    com_ports[1].device = 1;
    serial_devices_init();
    ASSERT_EQ(added.size(), 2u);

    power_on(CHAR_COM_RTS, 0);
    power_on(CHAR_COM_RTS, 1);

    send({ 0xde, 0xad, 0xbe, 0xef }, 0);
    rx.clear();
    drain(100, 1);
    EXPECT_EQ(rx, (std::vector<uint8_t> { 0xde, 0xad, 0xbe, 0xef }));
}

/* --- IrLAP tests --- */

TEST_F(IrdaTest, SnrmNegotiatesParametersAndEntersNrm)
{
    open_dongle();
    power_on();

    /* Offer 9600 | 19200 | 38400 | 57600 | 115200 -> expects 115200 (0x20). */
    auto const frames = connect_lap({ 0x01, 0x01, 0x3e, 0x83, 0x01, 0x10, 0x84, 0x01, 0x04, 0x85, 0x01, 0x20, 0x08, 0x01, 0x04 });
    ASSERT_EQ(frames.size(), 1u);

    auto const &ua = frames[0];
    ASSERT_GE(ua.size(), 10u);
    EXPECT_EQ(ua[0], 0xfe);
    EXPECT_EQ(ua[1], 0x73);
    EXPECT_EQ(get_le32(ua, 2), peer_addr);
    EXPECT_EQ(get_le32(ua, 6), 0x01020304u);

    /* Verify UA started with NDM 10 XBOFs before switching. */
    ASSERT_GE(rx.size(), 11u);
    for (int i = 0; i < 10; i++)
        EXPECT_EQ(rx[i], XBOF);
    EXPECT_EQ(rx[10], BOF);

    /* Parse negotiated baud rate (0x20 = 115200) and link disc (0x04 = 12s). */
    bool saw_baud = false;
    bool saw_disc = false;
    for (size_t pos = 10; pos + 2 <= ua.size();) {
        uint8_t pi = ua[pos];
        uint8_t pl = ua[pos + 1];
        ASSERT_LE(pos + 2 + pl, ua.size());
        if (pi == 0x01 && pl == 1) {
            EXPECT_EQ(ua[pos + 2], 0x20);
            saw_baud = true;
        } else if (pi == 0x08 && pl == 1) {
            EXPECT_EQ(ua[pos + 2], 0x04);
            saw_disc = true;
        }
        pos += 2 + pl;
    }
    EXPECT_TRUE(saw_baud);
    EXPECT_TRUE(saw_disc);

    /* Negotiated 2 XBOFs apply on the next frame (RR poll). */
    auto const rr = poll_rr();
    ASSERT_EQ(rr.size(), 1u);
    EXPECT_EQ(rr[0][0], CADDR_CONN);
    EXPECT_EQ(rr[0][1], 0x11);
    ASSERT_GE(rx.size(), 3u);
    EXPECT_EQ(rx[0], XBOF);
    EXPECT_EQ(rx[1], XBOF);
    EXPECT_EQ(rx[2], BOF);
}

TEST_F(IrdaTest, SnrmAdvertisesOnlySupportedEsi9680Bauds)
{
    open_dongle();
    power_on();

    /* Offer only 38400 (0x08) and 57600 (0x10), neither supported by ESI-9680 -> falls back to 9600 (0x02). */
    auto const frames = connect_lap({ 0x01, 0x01, 0x18 });
    ASSERT_EQ(frames.size(), 1u);
    EXPECT_EQ(frames[0][10], 0x01);
    EXPECT_EQ(frames[0][11], 0x01);
    EXPECT_EQ(frames[0][12], 0x02);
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

    /* Back in NDM: discovery works again. */
    EXPECT_EQ(discover().size(), 1u);
}

TEST_F(IrdaTest, TestFrameEchoesSwappedAddressesAndPayload)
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
}

TEST_F(IrdaTest, OutOfOrderIframeTriggersRejAndRecovers)
{
    open_dongle();
    power_on();
    ASSERT_EQ(connect_lap().size(), 1u);

    /* Send ns=2 when vr=0 -> expects REJ requesting nr=0. */
    auto const rej = transact(i_frame(CADDR_CONN, 0, 2, true, { 0x80, 0x20, 0x01, 0x00 }));
    ASSERT_EQ(rej.size(), 1u);
    EXPECT_EQ(rej[0], (std::vector<uint8_t> { CADDR_CONN, 0x19 }));

    /* Resend ns=0 -> accepted normally. */
    auto const ok = send_i({ 0x80, 0x20, 0x01, 0x00 });
    ASSERT_EQ(ok.size(), 1u);
    EXPECT_EQ(ok[0][4], 0x81);
}

TEST_F(IrdaTest, RnrHoldsQueuedIframesUntilRr)
{
    open_dongle();
    power_on();
    ASSERT_EQ(connect_lap().size(), 1u);

    /* Send LMP CONNECT without poll bit so UA/CNF stays queued. */
    auto const empty = send_i({ 0x80, 0x20, 0x01, 0x00 }, false);
    EXPECT_TRUE(empty.empty());

    /* Poll with RNR -> only RR returned, queued I-frame held. */
    auto const rnr_rsp = poll_rr(0x05);
    ASSERT_EQ(rnr_rsp.size(), 1u);
    EXPECT_EQ(rnr_rsp[0][1] & 0x0f, 0x01);

    /* Poll with RR -> queued LMP CONNECT CNF delivered. */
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
    /* Pretend we missed frame 0: send REJ with nr=0. */
    tx_vr = 0;
    auto const retx_rej = transact(s_frame(CADDR_CONN, 0, 0x09, true));
    ASSERT_EQ(retx_rej.size(), 1u);
    EXPECT_EQ(retx_rej[0], first[0]);

    /* And SREJ with nr=0. */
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

TEST_F(IrdaTest, IasReportsDeviceAndObexEntriesAndErrors)
{
    open_dongle();
    power_on();
    ASSERT_EQ(connect_lap().size(), 1u);

    auto const cnf = send_i({ 0x80 | 0x00, 0x20, 0x01, 0x00 });
    ASSERT_EQ(cnf.size(), 1u);
    EXPECT_EQ(cnf[0][4], 0x81);

    /* Device:DeviceName -> ASCII string "IrDA OBEX" */
    auto const name = send_i(ias_gvc_req(0x20, "Device", "DeviceName"));
    ASSERT_EQ(name.size(), 1u);
    ASSERT_GE(name[0].size(), 14u);
    EXPECT_EQ(name[0][4], 0x84);
    EXPECT_EQ(name[0][5], 0x00);
    EXPECT_EQ(name[0][10], 0x03);
    EXPECT_EQ(name[0][11], 0x00);
    EXPECT_EQ(std::string(name[0].begin() + 13, name[0].end()), "IrDA OBEX");

    /* Device:IrLMPSupport -> octet seq { 0x01, 0x00, 0x00 } */
    auto const supp = send_i(ias_gvc_req(0x20, "Device", "IrLMPSupport"));
    ASSERT_EQ(supp.size(), 1u);
    EXPECT_EQ(supp[0][10], 0x02);
    EXPECT_EQ(get_be16(supp[0], 11), 3u);
    EXPECT_EQ(supp[0][13], 0x01);

    /* OBEX:IrDA:TinyTP:LsapSel -> integer 4 */
    auto const obex = send_i(ias_gvc_req(0x20, "OBEX", "IrDA:TinyTP:LsapSel"));
    ASSERT_EQ(obex.size(), 1u);
    EXPECT_EQ(obex[0][5], 0x00);
    EXPECT_EQ(obex[0][10], 0x01);
    EXPECT_EQ(get_be32(obex[0], 11), 4u);

    /* OBEX:IrXfer:IrDA:TinyTP:LsapSel -> integer 4 */
    auto const xfer = send_i(ias_gvc_req(0x20, "OBEX:IrXfer", "IrDA:TinyTP:LsapSel"));
    ASSERT_EQ(xfer.size(), 1u);
    EXPECT_EQ(xfer[0][5], 0x00);
    EXPECT_EQ(get_be32(xfer[0], 11), 4u);

    /* Errors: no class, no attribute, unsupported opcode */
    auto const no_cls = send_i(ias_gvc_req(0x20, "Missing", "Attr"));
    ASSERT_EQ(no_cls.size(), 1u);
    EXPECT_EQ(no_cls[0][5], 0x01);

    auto const no_attr = send_i(ias_gvc_req(0x20, "OBEX", "Missing"));
    ASSERT_EQ(no_attr.size(), 1u);
    EXPECT_EQ(no_attr[0][5], 0x02);

    auto const unsup = send_i({ 0x00, 0x20, 0x81 });
    ASSERT_EQ(unsup.size(), 1u);
    EXPECT_EQ(unsup[0][4], 0x81);
    EXPECT_EQ(unsup[0][5], 0xff);
}

TEST_F(IrdaTest, TinyTpReassemblesFragmentedSduAndHoldsForCredit)
{
    open_dongle();
    power_on();
    ASSERT_EQ(connect_lap().size(), 1u);

    /* Connect TinyTP with 0 initial credit to verify response waits for credit. */
    connect_obex_ttp(0x10, 0);

    std::vector<uint8_t> conn_pkt = { 0x80, 0x00, 0x07, 0x10, 0x00, 0x10, 0x00 };
    /* First fragment (M=1). Expects a credit-only frame back. */
    std::vector<uint8_t> f1 = { 0x04, 0x10, 0x80 };
    f1.insert(f1.end(), conn_pkt.begin(), conn_pkt.begin() + 3);
    auto const r1 = send_i(f1);
    ASSERT_EQ(r1.size(), 1u);
    ASSERT_EQ(r1[0].size(), 5u);
    EXPECT_EQ(r1[0][4], 0x01); /* +1 credit returned */

    /* Final fragment (M=0), still 0 credit granted to server -> server returns credit-only, holds OBEX rsp. */
    std::vector<uint8_t> f2 = { 0x04, 0x10, 0x00 };
    f2.insert(f2.end(), conn_pkt.begin() + 3, conn_pkt.end());
    auto const r2 = send_i(f2);
    ASSERT_EQ(r2.size(), 1u);
    ASSERT_EQ(r2[0].size(), 5u);
    EXPECT_EQ(r2[0][4], 0x01);

    /* Now send a credit-only frame granting 1 credit -> server sends held OBEX CONNECT SUCCESS. */
    auto const r3 = send_i({ 0x04, 0x10, 0x01 });
    ASSERT_EQ(r3.size(), 1u);
    ASSERT_GE(r3[0].size(), 12u);
    EXPECT_EQ(r3[0][5], 0xa0);
    EXPECT_EQ(get_be16(r3[0], 6), 7u);
}

/* --- OBEX server tests --- */

TEST_F(IrdaTest, ObexConnectEchoesWhoHeaderAndHandlesPutToInbox)
{
    auto const dir = make_temp_dir();
    cfg_inbox_dir  = dir.string();

    open_dongle();
    power_on();
    ASSERT_EQ(connect_lap().size(), 1u);
    connect_obex_ttp();

    std::vector<uint8_t> who = { 0xaa, 0xbb, 0xcc, 0xdd, 0x11, 0x22, 0x33, 0x44 };
    std::vector<uint8_t> cbody = { 0x10, 0x00, 0x08, 0x00 };
    auto                 whoh = obex_bytes_hdr(0x4a, who);
    cbody.insert(cbody.end(), whoh.begin(), whoh.end());

    auto const crsp = send_obex(obex_pkt(0x80, cbody));
    ASSERT_EQ(crsp.size(), 10u + who.size());
    EXPECT_EQ(crsp[0], 0xa0);
    EXPECT_EQ(get_be16(crsp, 1), 10u + who.size());
    EXPECT_EQ(crsp[7], 0x4a);
    EXPECT_EQ(std::vector<uint8_t>(crsp.begin() + 10, crsp.end()), who);

    /* Multi-chunk PUT: first chunk non-final (CONTINUE), second chunk final (SUCCESS). */
    auto p1 = obex_name_hdr("hello.txt");
    auto l1 = std::vector<uint8_t> { 0xc3, 0x00, 0x00, 0x00, 0x0b };
    auto b1 = obex_bytes_hdr(0x48, { 'H', 'e', 'l', 'l', 'o' });
    p1.insert(p1.end(), l1.begin(), l1.end());
    p1.insert(p1.end(), b1.begin(), b1.end());
    EXPECT_EQ(send_obex(obex_pkt(0x02, p1)), (std::vector<uint8_t> { 0x90, 0x00, 0x03 }));

    auto b2 = obex_bytes_hdr(0x49, { ' ', 'W', 'o', 'r', 'l', 'd' });
    EXPECT_EQ(send_obex(obex_pkt(0x82, b2)), (std::vector<uint8_t> { 0xa0, 0x00, 0x03 }));
    EXPECT_EQ(read_file_contents(dir / "hello.txt"), "Hello World");

    /* Path traversal filename is stripped to basename and duplicate gets _1 suffix. */
    auto p2 = obex_name_hdr("../../sub\\hello.txt");
    auto b3 = obex_bytes_hdr(0x49, { '2' });
    p2.insert(p2.end(), b3.begin(), b3.end());
    EXPECT_EQ(send_obex(obex_pkt(0x82, p2)), (std::vector<uint8_t> { 0xa0, 0x00, 0x03 }));
    EXPECT_EQ(read_file_contents(dir / "hello_1.txt"), "2");

    /* Zero-byte file with End-of-Body succeeds. */
    auto p3 = obex_name_hdr("empty.bin");
    auto b4 = obex_bytes_hdr(0x49, {});
    p3.insert(p3.end(), b4.begin(), b4.end());
    EXPECT_EQ(send_obex(obex_pkt(0x82, p3)), (std::vector<uint8_t> { 0xa0, 0x00, 0x03 }));
    ASSERT_TRUE(std::filesystem::exists(dir / "empty.bin"));
    EXPECT_EQ(std::filesystem::file_size(dir / "empty.bin"), 0u);

    /* ABORT discards partial PUT without saving. */
    auto p4 = obex_name_hdr("aborted.txt");
    auto b5 = obex_bytes_hdr(0x48, { 'X' });
    p4.insert(p4.end(), b5.begin(), b5.end());
    EXPECT_EQ(send_obex(obex_pkt(0x02, p4)), (std::vector<uint8_t> { 0x90, 0x00, 0x03 }));
    EXPECT_EQ(send_obex(obex_pkt(0xff, {})), (std::vector<uint8_t> { 0xa0, 0x00, 0x03 }));
    EXPECT_FALSE(std::filesystem::exists(dir / "aborted.txt"));

    /* Empty DELETE-style PUT -> Forbidden. */
    EXPECT_EQ(send_obex(obex_pkt(0x82, obex_name_hdr("hello.txt"))),
              (std::vector<uint8_t> { 0xc3, 0x00, 0x03 }));

    /* GET and SETPATH -> Not Implemented. */
    EXPECT_EQ(send_obex(obex_pkt(0x83, {})), (std::vector<uint8_t> { 0xd1, 0x00, 0x03 }));
    EXPECT_EQ(send_obex(obex_pkt(0x85, {})), (std::vector<uint8_t> { 0xd1, 0x00, 0x03 }));

    /* DISCONNECT -> Success. */
    EXPECT_EQ(send_obex(obex_pkt(0x81, {})), (std::vector<uint8_t> { 0xa0, 0x00, 0x03 }));

    /* Operations after disconnect -> Bad Request. */
    EXPECT_EQ(send_obex(obex_pkt(0x82, obex_bytes_hdr(0x49, { 'a' }))),
              (std::vector<uint8_t> { 0xc0, 0x00, 0x03 }));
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

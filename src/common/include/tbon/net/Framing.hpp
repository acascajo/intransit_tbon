#pragma once
#include <tbon/data/Packet.hpp>

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace tbon {
namespace framing {

inline constexpr std::size_t kHeaderSize = 5;

inline constexpr uint32_t kDefaultMaxMessageBytes = 64u * 1024u * 1024u;

struct Frame {
    MsgType     type = MsgType::LEAF_SAMPLE;
    std::string payload;
};

// Falso cuando un byte no es uno de los valores conocidos para MsgType
bool to_msg_type(uint8_t raw, MsgType& out);

const char* name(MsgType type);

bool encode(MsgType type, std::string_view payload, uint32_t max_message_bytes,
            std::string& out, std::string* error = nullptr);

enum class Decoded {
    Frame,      
    NeedMore,   
    Skipped,    
    Fatal,      
};


class Decoder {
public:
    explicit Decoder(uint32_t max_message_bytes = kDefaultMaxMessageBytes);

    void append(const char* data, std::size_t len);

    Decoded next(Frame& out, std::string* error = nullptr);

    bool        has_partial_message() const;
    std::size_t buffered_bytes() const;

    uint32_t max_message_bytes() const { return max_message_bytes_; }

    void reset();

private:
    void compact();

    std::vector<char> buf_;
    std::size_t       read_pos_ = 0;
    uint32_t          max_message_bytes_;
    bool              fatal_ = false;
};

} // namespace framing
} // namespace tbon

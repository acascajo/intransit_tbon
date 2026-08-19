#include <gtest/gtest.h>

#include <tbon/data/Packet.hpp>
#include <tbon/net/Framing.hpp>

#include <cstdint>
#include <string>

using namespace tbon;

namespace {

// Hand-built frames, so the tests can produce what a well-behaved peer never
// would: a bogus length, an unknown type.
std::string raw_frame(uint8_t type, const std::string& body, uint32_t declared_length) {
    std::string out;
    out.push_back(static_cast<char>((declared_length >> 24) & 0xFF));
    out.push_back(static_cast<char>((declared_length >> 16) & 0xFF));
    out.push_back(static_cast<char>((declared_length >>  8) & 0xFF));
    out.push_back(static_cast<char>( declared_length        & 0xFF));
    out.push_back(static_cast<char>(type));
    out += body;
    return out;
}

} // namespace

TEST(Framing, RoundTripsThroughTheDecoder) {
    std::string wire;
    ASSERT_TRUE(framing::encode(MsgType::LEAF_SAMPLE, "first", framing::kDefaultMaxMessageBytes, wire));
    ASSERT_TRUE(framing::encode(MsgType::SUMMARY, "second", framing::kDefaultMaxMessageBytes, wire));

    framing::Decoder decoder;
    decoder.append(wire.data(), wire.size());

    framing::Frame frame;
    ASSERT_EQ(decoder.next(frame), framing::Decoded::Frame);
    EXPECT_EQ(frame.type, MsgType::LEAF_SAMPLE);
    EXPECT_EQ(frame.payload, "first");

    ASSERT_EQ(decoder.next(frame), framing::Decoded::Frame);
    EXPECT_EQ(frame.type, MsgType::SUMMARY);
    EXPECT_EQ(frame.payload, "second");

    EXPECT_EQ(decoder.next(frame), framing::Decoded::NeedMore);
    EXPECT_FALSE(decoder.has_partial_message());
}

TEST(Framing, ReassemblesAcrossArbitraryChunkBoundaries) {
    const std::string payload(4096, 'x');
    std::string wire;
    ASSERT_TRUE(framing::encode(MsgType::MODEL_UPDATE, payload, framing::kDefaultMaxMessageBytes, wire));

    // One byte at a time is the worst case a stream can hand us.
    framing::Decoder decoder;
    framing::Frame   frame;
    for (std::size_t i = 0; i + 1 < wire.size(); ++i) {
        decoder.append(wire.data() + i, 1);
        ASSERT_EQ(decoder.next(frame), framing::Decoded::NeedMore) << "at byte " << i;
    }
    decoder.append(wire.data() + wire.size() - 1, 1);

    ASSERT_EQ(decoder.next(frame), framing::Decoded::Frame);
    EXPECT_EQ(frame.type, MsgType::MODEL_UPDATE);
    EXPECT_EQ(frame.payload, payload);
}

TEST(Framing, RefusesALengthOverTheLimitWithoutBufferingIt) {
    framing::Decoder decoder(1024);
    const std::string header = raw_frame(static_cast<uint8_t>(MsgType::LEAF_SAMPLE), "", 4096);
    decoder.append(header.data(), header.size());

    framing::Frame frame;
    std::string    error;
    EXPECT_EQ(decoder.next(frame, &error), framing::Decoded::Fatal);
    EXPECT_NE(error.find("exceeds"), std::string::npos) << error;
}

TEST(Framing, SkipsAnUnknownTypeAndStaysInSync) {
    std::string wire = raw_frame(0x7F, "from a newer version", 20);
    ASSERT_TRUE(framing::encode(MsgType::LEAF_SAMPLE, "still here",
                                framing::kDefaultMaxMessageBytes, wire));

    framing::Decoder decoder;
    decoder.append(wire.data(), wire.size());

    framing::Frame frame;
    std::string    error;
    ASSERT_EQ(decoder.next(frame, &error), framing::Decoded::Skipped);
    EXPECT_NE(error.find("unknown message type"), std::string::npos) << error;

    ASSERT_EQ(decoder.next(frame), framing::Decoded::Frame);
    EXPECT_EQ(frame.payload, "still here");
}

TEST(Framing, EncodingRefusesAnOversizedPayload) {
    std::string wire;
    std::string error;
    EXPECT_FALSE(framing::encode(MsgType::MODEL_UPDATE, std::string(2048, 'z'), 1024, wire, &error));
    EXPECT_NE(error.find("exceeds"), std::string::npos) << error;
    EXPECT_TRUE(wire.empty());
}
// src/models/mistral5/pass_plan.hpp - how many chunks a pass of prompt rows takes (no GPU types, so a CPU test can read it).
#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::models::mistral5 {

constexpr uint64_t kPeerReadFloor = 64ull << 20;

/// The optional return buffer must leave the peer's minimum free space intact.
inline bool peer_output_fits(uint64_t free, uint64_t bytes) {
    return free >= kPeerReadFloor && free - kPeerReadFloor >= bytes;
}

struct IndexSlices {
    int rows = 0;
    int keys = 0;
    int parts = 0;
};

/// Three 32-row query panels at a time, keeping each score matrix within 24 MiB.
/// A list has 'take' position/score pairs plus a count. Each level starts at a 256-byte boundary.
inline IndexSlices index_slices(int rows, int limit, int64_t keys, int64_t scores, int take, int fan, uint64_t bytes) {
    constexpr int width = 96, slice = 65536;
    if (limit < width || rows < width || scores < width * slice || take <= 0 || take > slice || fan < 2) return {};
    if (keys <= 2 * slice || keys > INT32_MAX) return {};
    const int parts = 1 + (int) ((keys - 1) / slice);
    const int groups = parts > fan ? 1 + (parts - 1) / fan : 0;
    auto list_bytes = [&](int n) {
        const uint64_t item = sizeof(uint64_t) * (uint64_t) take + sizeof(int);
        return ((uint64_t) width * n * item + 255) & ~uint64_t{255};
    };
    if (list_bytes(parts) + list_bytes(groups) > bytes) return {};
    return {width, slice, parts};
}

/// Only a single chunk can skip the peer weights without giving up their reuse across chunks.
inline bool peer_read(bool enabled, int peers, bool direct, int rows, int chunk) {
    return enabled && peers == 1 && direct && rows > 0 && rows <= chunk;
}

/// An idle tensor pair can reuse the staged experts over a bounded group of chunks. Once
/// another request starts, the scheduler again yields to it at each ordinary grid boundary.
inline int tensor_grid_rows(int grid, int slots, bool direct) {
    return direct && slots > 1 ? 2 * grid : grid;
}

/// At small prompt sizes a full pass spends more time staging cold experts than
/// wide verification windows spend evaluating just the selected experts.
inline int tensor_window_cutoff(int ordinary, bool direct, bool wide) {
    return direct && wide ? 1536 : ordinary;
}

/// The full-width chunks a pass's streams can hold: the first one's, and one more per `stream` bytes of the `free` bytes (with what
/// the tier lent) above `held`, at most `chunks` (those the rows take) and `most`.
inline int room_chunks(uint64_t free, uint64_t held, uint64_t stream, int chunks, int most) {
    const uint64_t spare = free > held ? free - held : 0;
    return (int) std::min<uint64_t>({(uint64_t) std::max(1, most), 1 + spare / std::max<uint64_t>(stream, 1),
                                     (uint64_t) std::max(1, chunks)});
}

/// The chunks of a pass over `rows` rows, `chunk` rows each: at most `cap` of the full width and, when the path has a stream for it
/// (`tail_rows` > 0), one more, short chunk of at most `tail_rows` rows after them. A last chunk of at most `window_rows` rows is left
/// to the window kernels. The pass then takes min(rows, chunks * chunk) rows; the rest is the next pass's.
inline int pass_chunks(int rows, int chunk, int cap, int tail_rows, int window_rows) {
    const int slots = cap + (tail_rows > 0 ? 1 : 0);
    int chunks = std::max(1, std::min(slots, (rows + chunk - 1) / chunk));
    if (chunks > 1 && rows - (chunks - 1) * chunk <= window_rows) --chunks;
    // the short slot's chunk is what is left of the pass (at most a full chunk): it has to fit that slot's streams
    if (chunks > cap && std::min(chunk, rows - (chunks - 1) * chunk) > tail_rows) --chunks;
    return chunks;
}

/// The rows of a read of `rows` rows at `pos` that go before its first full chunk so that every chunk ends on a multiple of `grid`
/// (absolute positions) or at the read's end: 0 from a multiple, all of them when the read ends before the next one.
inline int grid_lead(int64_t pos, int rows, int grid) {
    const int64_t in = pos % grid;
    return in == 0 ? 0 : (int) std::min<int64_t>(rows, grid - in);
}

/// The bytes above the floor to ask of the tier for a prompt that needs `need`, `avail` of them there now (`loan` of those the
/// tier's loan, one block). The staging is one block too (`staging` bytes): when the free memory beside the loan, the `floor`
/// included (the prompt leaves as much of the loan unused), cannot hold it, the loan has to hold it whole, however much the two
/// have together. A prompt fits once avail >= the result.
inline uint64_t staging_need(uint64_t need, uint64_t avail, uint64_t loan, uint64_t floor, uint64_t staging) {
    const uint64_t beside = avail > loan ? avail - loan : 0;
    return beside + floor >= staging ? need : std::max(need, beside + staging);
}

}  // namespace basalt::models::mistral5

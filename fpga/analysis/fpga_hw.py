"""Hardware implications of the cache precision for the XEM7310 accelerator.

Every number carries its provenance:
  [report]   read from the routed Vivado utilization / timing reports in the repository
  [source]   a constant of llama_fp4.h / llama_fp4.cpp
  [readme]   stated in the repository README, measured by its authors on the board, not reproduced
  [analytic] computed here from the above (block-RAM geometry, loop structure); not synthesized

Block-RAM geometry used for the analytic rows (Xilinx 7-series): a RAMB36 is 36,864 bits and
holds 1024 words of 36 bits; a RAMB18 holds 512 words of 36 bits. The cache is stored as one
288-bit word per (layer, position) for keys and one for values; layers 0-3 share a 1024-deep
memory and layer 4 has its own 256-deep memory (source). That mapping gives 16 RAMB36 + 16 RAMB18
for the built int8 cache, and the report shows exactly 16 RAMB18 in the whole design.

usage: fpga_hw.py <out.json>
"""
import json
import math
import sys

L, KVH, HS, SEQ, VOCAB, SEQ_MODEL = 5, 4, 8, 256, 512, 512                 # [source], checkpoint header
ROW_ELEMS = KVH * HS                                                        # 32 keys or 32 values per row
EXP_BITS = 8                                                                # one exponent per kv head
REPORT = {"device": "xc7a75tfgg484-1", "luts": 40058, "luts_avail": 47200, "bram_tiles": 82, "bram_avail": 105,
          "ramb36": 74, "ramb18": 16, "dsp": 152, "dsp_avail": 180, "ffs": 41915,
          "kernel_clock_ns": 7.5, "kernel_clock_mhz": 133.333, "wns_ns": 0.046, "whs_ns": 0.024}
README = {"tok_per_s_on_chip": 13333, "tok_per_s_stream_usb": 9053, "cycles_per_token_256": 10000,
          "cycles_8_positions_cosim": 75490}


def row_bits(payload_bits, exp=True):
    return ROW_ELEMS * payload_bits + (KVH * EXP_BITS if exp else 0)


def tiles(kbits, vbits, positions=SEQ, kexp=True, vexp=True):
    """block-RAM tiles for the cache with the built memory structure, at `positions` positions"""
    scale = positions / SEQ
    t = 0.0
    for w in (row_bits(kbits, kexp), row_bits(vbits, vexp)):
        cols = math.ceil(w / 36)
        t += cols * math.ceil(scale) * 1.0     # layers 0-3: 1024 x 36 per column = one RAMB36 per 256 positions
        t += cols * math.ceil(scale) * 0.5     # layer 4: 256 deep in a RAMB18 (half used at 256 positions)
    return t


built_cache_tiles = tiles(8, 8)
other_tiles = REPORT["bram_tiles"] - built_cache_tiles
elems_per_pos = 2 * L * ROW_ELEMS
rows = []
for name, kb, vb, exp in [("fp32", 32, 32, False), ("fp16", 16, 16, False), ("int16", 16, 16, True), ("int8 (built)", 8, 8, True),
                          ("int6", 6, 6, True), ("int5", 5, 5, True), ("int4", 4, 4, True), ("int3", 3, 3, True), ("int2", 2, 2, True),
                          ("K int8 / V int4", 8, 4, True), ("K int8 / V int3", 8, 3, True), ("K int6 / V int4", 6, 4, True)]:
    bits_pos = L * (row_bits(kb, exp) + row_bits(vb, exp))
    t = tiles(kb, vb, kexp=exp, vexp=exp)
    budget_bits = built_cache_tiles * 36864
    free_bits = (REPORT["bram_avail"] - other_tiles) * 36864
    rows.append({"format": name, "bits_per_element": bits_pos / elems_per_pos, "bits_per_position": bits_pos,
                 "bytes_per_position": bits_pos / 8, "cache_bits_256": bits_pos * SEQ,
                 "compression_vs_fp32": 32 * elems_per_pos / bits_pos,
                 "cache_tiles_256": t, "design_tiles_256": other_tiles + t,
                 "fits_xc7a75t_256": other_tiles + t <= REPORT["bram_avail"],
                 "positions_in_built_cache_budget": min(int(budget_bits // bits_pos), 10 ** 6),
                 "positions_in_all_free_bram": int(free_bits // bits_pos)})

# attention scan: pass A and pass C each read one row per clock (II = 1 pragmas) for positions 0..p
scan = lambda p: 2 * L * (p + 1)
avg_scan = sum(scan(p) for p in range(SEQ)) / SEQ
hw = {
    "report": REPORT, "readme": README,
    "source": {"layers": L, "kv_heads": KVH, "head_size": HS, "positions_on_chip": SEQ, "model_max_positions": SEQ_MODEL,
               "cache_row_bits": row_bits(8), "elements_per_position": elems_per_pos},
    "analytic": {
        "cache_bits_built": L * 2 * row_bits(8) * SEQ,
        "cache_tiles_built": built_cache_tiles, "cache_ramb36_built": 16, "cache_ramb18_built": 16,
        "non_cache_tiles": other_tiles,
        "cache_share_of_used_bram": built_cache_tiles / REPORT["bram_tiles"],
        "weights_rom_bits": 2176 * 576, "weights_bits_per_weight": 4.5, "weights_compression_vs_fp32": 32 / 4.5,
        "token_ids_bits_per_position": math.log2(VOCAB),
        "scan_cycles_at_position_255": scan(SEQ - 1), "scan_cycles_average_256": avg_scan,
        "scan_share_of_reported_cycles": avg_scan / README["cycles_per_token_256"],
        "cache_bits_read_per_token_average": avg_scan * row_bits(8),
        "cache_bits_read_per_token_at_255": scan(SEQ - 1) * row_bits(8),
        "cache_read_rate_average_bits_per_s": avg_scan * row_bits(8) * README["tok_per_s_on_chip"],
        "cache_read_rate_peak_bits_per_s": row_bits(8) * REPORT["kernel_clock_mhz"] * 1e6,
        "tok_per_s_check": REPORT["kernel_clock_mhz"] * 1e6 / README["cycles_per_token_256"],
    },
    "formats": rows,
}
json.dump(hw, open(sys.argv[1], "w"), indent=1)
a = hw["analytic"]
print(f"[report]   {REPORT['device']}: {REPORT['luts']} LUTs ({100 * REPORT['luts'] / REPORT['luts_avail']:.1f}%), "
      f"{REPORT['bram_tiles']}/{REPORT['bram_avail']} block-RAM tiles ({REPORT['ramb36']} RAMB36 + {REPORT['ramb18']} RAMB18), "
      f"{REPORT['dsp']}/{REPORT['dsp_avail']} DSP; clock {REPORT['kernel_clock_ns']} ns, slack {REPORT['wns_ns']} ns")
print(f"[analytic] int8 cache: {a['cache_bits_built']} bits = {a['cache_tiles_built']:.0f} tiles "
      f"({100 * a['cache_share_of_used_bram']:.0f}% of the block RAM used); the rest of the design: {a['non_cache_tiles']:.0f} tiles")
print(f"[analytic] attention scans: {a['scan_cycles_average_256']:.0f} cycles per token on average over 256 positions "
      f"({100 * a['scan_share_of_reported_cycles']:.0f}% of the reported {README['cycles_per_token_256']}), {a['scan_cycles_at_position_255']} at position 255")
print(f"[analytic] cache bits read per token: {a['cache_bits_read_per_token_average'] / 8e3:.1f} kB average, "
      f"{a['cache_bits_read_per_token_at_255'] / 8e3:.1f} kB at position 255; {a['cache_read_rate_average_bits_per_s'] / 1e9:.2f} Gb/s at "
      f"{README['tok_per_s_on_chip']} tok/s [readme]; one {row_bits(8)}-bit row per clock = {a['cache_read_rate_peak_bits_per_s'] / 1e9:.1f} Gb/s during a scan")
print(f"\n{'cache format':18s} {'bits/elt':>8s} {'B/pos':>7s} {'x fp32':>7s} {'tiles@256':>9s} {'design':>7s} {'fits':>5s} {'pos in built budget':>20s} {'pos in all free BRAM':>21s}")
for r in rows:
    print(f"{r['format']:18s} {r['bits_per_element']:8.2f} {r['bytes_per_position']:7.0f} {r['compression_vs_fp32']:7.2f} "
          f"{r['cache_tiles_256']:9.1f} {r['design_tiles_256']:7.1f} {'yes' if r['fits_xc7a75t_256'] else 'NO':>5s} "
          f"{r['positions_in_built_cache_budget']:20d} {r['positions_in_all_free_bram']:21d}")

# FPGA accelerator

This accelerator runs Andrej Karpathy's stories260K model (5 layers, width 64, vocabulary 512) entirely on an Opal Kelly XEM7310 (Xilinx Artix-7 XC7A75T). I built it before the paper, which uses it as a hardware case study. The design, its performance and how to run it are described in [xem7310/README.md](xem7310/README.md).

| Path | Contents |
| --- | --- |
| `xem7310/fp4/` | Kernel in Vitis HLS C++, which is also the bit-exact software model, with weights, tokenizer and golden outputs |
| `xem7310/rtl/` | Board top level, USB command processor and its testbench (SystemVerilog) |
| `xem7310/host/` | Host program over FrontPanel USB |
| `xem7310/bitstreams/` | Timing and utilization reports of the built design |
| `llama/` | Checkpoint-to-ROM converter and reference dump |
| `analysis/` | Instrumented copy of the software model and the scripts for the case study |

## Checks

Run from the repository root. `AP` is the `include/` folder of [HLS_arbitrary_Precision_Types](https://github.com/Xilinx/HLS_arbitrary_Precision_Types), and `CK` is `stories260K.bin` from [karpathy/tinyllamas](https://huggingface.co/karpathy/tinyllamas).

```bash
mkdir -p build

# Command-processor testbench (Icarus Verilog): prints TB_CMD_PROC PASS
iverilog -g2012 -o build/tb.vvp fpga/xem7310/rtl/fp_cmd_proc.sv fpga/xem7310/rtl/tb_fp_cmd_proc.sv
vvp build/tb.vvp

# Software model against the golden tokens: prints golden check PASS
g++ -O3 -march=native -ffp-contract=off -I$AP -Ifpga/analysis -Ifpga/xem7310/fp4 \
    -o build/fp4_eval fpga/analysis/fp4_eval.cpp fpga/analysis/llama_fp4_inst.cpp
./build/fp4_eval golden fpga/xem7310/fp4/golden

# Regenerate the weight ROM
python fpga/llama/fp4/convert.py $CK build/model_rom.h
```

Building the bitstream needs Vivado and Vitis HLS 2022.2 and Opal Kelly's FrontPanel HDL, which is not included.

## Case-study results

`../results/fpga/fpga_numbers.json` lists every hardware number in the paper with its source; `ACCEL/` in a source path means this folder. The findings are in [../docs/FPGA_CASE_STUDY.md](../docs/FPGA_CASE_STUDY.md).

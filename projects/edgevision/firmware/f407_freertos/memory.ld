ENTRY(Reset_Handler)
/* Conservative standalone layout, no bootloader offset and no CCM DMA. */
MEMORY {
  FLASH (rx)  : ORIGIN = 0x08000000, LENGTH = 512K
  SRAM  (rwx) : ORIGIN = 0x20000000, LENGTH = 128K
}
_stack_top = ORIGIN(SRAM) + LENGTH(SRAM);
_stack_low = _stack_top - 2048;
SECTIONS {
  .vectors : { KEEP(*(.vectors)) } > FLASH
  .text : { *(.text*) *(.rodata*) . = ALIGN(4); } > FLASH
  .ARM.exidx : { *(.ARM.exidx*) } > FLASH
  .data : {
    _data_start = .;
    *(.data*) . = ALIGN(4);
    _data_end = .;
  } > SRAM AT > FLASH
  _data_image = LOADADDR(.data);
  .bss (NOLOAD) : {
    _zero_start = .;
    *(.bss*) *(COMMON) . = ALIGN(4);
    _zero_end = .;
  } > SRAM
  .dma (NOLOAD) : {
    . = ALIGN(4);
    _dma_start = .;
    *(.dma)
    _dma_end = .;
  } > SRAM
  ASSERT(_dma_end <= _stack_low, "static objects overlap exception stack")
  ASSERT(SIZEOF(.dma) == 1068, "unexpected DMA buffer size or alignment")
  ASSERT(SIZEOF(.vectors) == 392, "unexpected vector count")
  /DISCARD/ : { *(.comment) *(.note*) }
}

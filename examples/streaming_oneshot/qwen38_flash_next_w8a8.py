"""Compatibility entry point for the Qwen3.8 Flash Next streaming CLI."""

if __package__:
    from .qwen38_flash_next_wna8 import main
else:
    from qwen38_flash_next_wna8 import main


if __name__ == "__main__":
    main()

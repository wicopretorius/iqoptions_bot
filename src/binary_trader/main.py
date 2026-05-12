"""Binary Trader entry point — delegates to bot_runner."""

from binary_trader.bot_runner import main as runner_main


def main() -> None:
    runner_main()


if __name__ == "__main__":
    main()

"""Unit tests for scripts and CLI parser."""

from run import build_parser


def test_cli_parser_flags():
    parser = build_parser()
    args = parser.parse_args(["--train", "--charts", "--simulate-sos"])
    assert args.train is True
    assert args.charts is True
    assert args.simulate_sos is True
    assert args.dashboard is False

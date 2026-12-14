import unittest
from unittest.mock import patch

from scripts.run_agent import read_user_message


class ReadUserMessageTests(unittest.TestCase):

    @patch("builtins.input", side_effect=[
        "请分析订单数据",
        "重点关注取消率",
        "END",
    ])
    def test_reads_multiline_message(self, mock_input):
        result = read_user_message()

        self.assertEqual(
            result,
            "请分析订单数据\n重点关注取消率",
        )

    @patch("builtins.input", side_effect=["END"])
    def test_empty_message(self, mock_input):
        self.assertEqual(read_user_message(), "")

    @patch("builtins.input", side_effect=["exit"])
    def test_exit_command(self, mock_input):
        self.assertIsNone(read_user_message())

    @patch("builtins.input", side_effect=["quit"])
    def test_quit_command(self, mock_input):
        self.assertIsNone(read_user_message())

    @patch("builtins.input", side_effect=EOFError)
    def test_eof(self, mock_input):
        self.assertIsNone(read_user_message())

    @patch("builtins.input", side_effect=KeyboardInterrupt)
    def test_keyboard_interrupt(self, mock_input):
        self.assertIsNone(read_user_message())


if __name__ == "__main__":
    unittest.main()
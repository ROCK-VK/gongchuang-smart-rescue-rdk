"""离线协议示例和流式拆包测试，不访问真实设备。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from uart_protocol import FrameParser, action_frame, build_frame


class ActionProtocolTest(unittest.TestCase):
    def test_examples_and_negative(self):
        self.assertEqual(action_frame(1, 1, 320).hex(), 'aa55160101400100000d')
        self.assertEqual(action_frame(2, 4, 150).hex(), 'aa55160204960000000d')
        self.assertEqual(action_frame(3, 5, 250).hex(), 'aa55160305fa0000000d')
        self.assertEqual(action_frame(4, 6).hex(), 'aa55160406000000000d')
        self.assertEqual(action_frame(5, 1, -1).hex(), 'aa55160501ffffffff0d')

    def test_invalid_arguments(self):
        for action, arg in [(0, 0), (9, 0), (7, 1), (8, 1), (1, 2001), (2, 1), (3, -1),
                            (6, 1), (4, 19), (5, 2001), (4, 20.5)]:
            with self.subTest(action=action, arg=arg), self.assertRaises(ValueError):
                action_frame(1, action, arg)

    def test_streaming_with_marker_inside_payload(self):
        frame = build_frame(0x82, 13, bytes([13, 4, 2, 1, 0]))
        parser = FrameParser()
        self.assertEqual(parser.feed(frame[:5]), [])
        packets = parser.feed(frame[5:] + frame)
        self.assertEqual(len(packets), 2)
        self.assertEqual(packets[0]['command_seq'], 13)
        self.assertEqual((packets[0]['action_id'], packets[0]['step'], packets[0]['status']), (4, 2, 1))
        self.assertEqual(packets[0]['action_text'], '抓捕')
        self.assertEqual(parser.error_count, 0)


if __name__ == '__main__':
    unittest.main()

import unittest
from src.prepare import convert

class ConversionTests(unittest.TestCase):
    def test_chat_conversion(self):
        result = convert({'messages': [{'role': 'user', 'content': 'Article'}, {'role': 'assistant', 'content': 'Summary'}]})
        self.assertEqual(result['contents'][1], {'role': 'model', 'parts': [{'text': 'Summary'}]})

    def test_existing_schema(self):
        record = {'contents': [{'role': 'user', 'parts': [{'text': 'Article'}]}, {'role': 'model', 'parts': [{'text': 'Summary'}]}]}
        self.assertEqual(convert(record), record)

    def test_empty_summary(self):
        with self.assertRaises(ValueError):
            convert({'messages': [{'role': 'user', 'content': 'Article'}, {'role': 'assistant', 'content': ''}]})

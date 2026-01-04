# SB-FRS Query Tool for Accountants

A Python tool that queries Singapore Statutory Board Financial Reporting Standards (SB-FRS) from the ASSB website and provides relevant guidance based on accounting questions.

## Features

- **Automatic Standard Identification**: Uses AI to identify which SB-FRS standards are relevant to your question
- **PDF Content Extraction**: Downloads and extracts text from official SB-FRS PDF documents
- **Intelligent Search**: Finds and extracts the most relevant paragraphs from standards
- **Caching**: Caches downloaded PDFs and extracted text for faster subsequent queries
- **Interactive Mode**: Ask multiple questions in a session

## Installation

1. Clone or download this directory
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Set up your OpenAI API key in a `.env` file:
   ```
   OPENAI_API_KEY=your_api_key_here
   ```

## Usage

### Command Line

```bash
# Ask a single question
python sbfrs_query.py "How do I recognise revenue with trade discount?"

# List all available standards
python sbfrs_query.py --list

# Interactive mode
python sbfrs_query.py --interactive

# Refresh standards index from website
python sbfrs_query.py --refresh
```

### As a Python Module

```python
from sbfrs_query import SBFRSQueryTool

tool = SBFRSQueryTool()

# Query a question
answer = tool.query("How do I recognise revenue with trade discount?")
print(answer)

# List all standards
tool.list_standards()
```

## Example Questions

- "How do I recognise revenue with trade discount?"
- "When should I capitalise borrowing costs?"
- "How do I account for government grants?"
- "What are the disclosure requirements for related party transactions?"
- "How do I measure inventory at lower of cost and net realisable value?"
- "When should I recognise a provision for warranties?"

## Data Source

This tool queries the official SB-FRS standards from:
https://www.assb.gov.sg/pronouncements/sb-frs/sb-frs-effective-as-at-1-january-2025/

## How It Works

1. **Index Standards**: Scrapes the ASSB website to build an index of all SB-FRS standards and their PDF URLs
2. **Identify Relevant Standards**: Uses GPT-4o-mini to identify which standards are most relevant to your question
3. **Extract Content**: Downloads the relevant PDFs and extracts text content
4. **Find Relevant Sections**: Uses GPT-4o to find and extract the most relevant paragraphs
5. **Synthesize Answer**: Combines the extracts into a comprehensive answer with citations

## Caching

The tool caches:
- Standards index in `cache/standards_index.json`
- Extracted PDF text in `cache/pdfs/`

To force a refresh, use `--refresh` or delete the cache directory.

## Requirements

- Python 3.10+
- OpenAI API key (for GPT-4o and GPT-4o-mini)
- Internet connection (for downloading standards)

## License

MIT License


# Activate the environment and run
cd /Users/limandrew/Documents/_code/sbfrs_query

# Ask a question
./sbfrs_venv/bin/python sbfrs_query.py "How do I recognise revenue with trade discount?"

# Interactive mode
./sbfrs_venv/bin/python sbfrs_query.py --interactive

# List all 45 SB-FRS standards
./sbfrs_venv/bin/python sbfrs_query.py --list
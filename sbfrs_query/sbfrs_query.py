"""
SB-FRS Query Tool for Accountants
Queries Singapore Statutory Board Financial Reporting Standards (SB-FRS)
and extracts relevant guidance based on accounting questions.
"""

import os
import re
import json
import hashlib
from pathlib import Path
from typing import Optional
import requests
from bs4 import BeautifulSoup
import PyPDF2
from io import BytesIO
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables from parent directory or current directory
load_dotenv(Path(__file__).parent.parent / ".env")
load_dotenv()

# Configuration
ASSB_URL = "https://www.assb.gov.sg/pronouncements/sb-frs/sb-frs-effective-as-at-1-january-2025/"
CACHE_DIR = Path(__file__).parent / "cache"
STANDARDS_CACHE = CACHE_DIR / "standards_index.json"
PDF_CACHE_DIR = CACHE_DIR / "pdfs"


class SBFRSQueryTool:
    """Tool to query SB-FRS standards for accounting guidance."""
    
    def __init__(self):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.standards = {}
        self.standards_content = {}
        
        # Ensure cache directories exist
        CACHE_DIR.mkdir(exist_ok=True)
        PDF_CACHE_DIR.mkdir(exist_ok=True)
        
        # Load or fetch standards index
        self._load_standards_index()
    
    def _load_standards_index(self):
        """Load standards index from cache or fetch from website."""
        if STANDARDS_CACHE.exists():
            with open(STANDARDS_CACHE, 'r') as f:
                self.standards = json.load(f)
            print(f"Loaded {len(self.standards)} standards from cache.")
        else:
            self._fetch_standards_index()
    
    def _fetch_standards_index(self):
        """Fetch and parse the SB-FRS standards index from ASSB website."""
        print("Fetching SB-FRS standards index from ASSB website...")
        
        try:
            response = requests.get(ASSB_URL, timeout=30)
            response.raise_for_status()
        except requests.RequestException as e:
            print(f"Error fetching standards index: {e}")
            return
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Find all PDF links
        for link in soup.find_all('a', href=True):
            href = link['href']
            if '.pdf' in href.lower() and 'SB_FRS' in href:
                # Extract standard reference from URL
                filename = href.split('/')[-1]
                
                # Parse standard number and title
                match = re.search(r'SB_FRS_(\d+|Conceptual_Framework|Preface)', filename)
                if match:
                    std_ref = match.group(1)
                    if std_ref == 'Conceptual_Framework':
                        std_key = 'SB-FRS Conceptual Framework'
                    elif std_ref == 'Preface':
                        std_key = 'Preface'
                    else:
                        std_key = f'SB-FRS {std_ref}'
                    
                    # Get the title from link text or parent
                    title = link.get_text(strip=True)
                    if not title or title in ['IG', 'IE', 'IE & IG', '-']:
                        continue
                    
                    # Skip implementation guidance files
                    if '_IG_' in filename or '_IE_' in filename:
                        continue
                    
                    # Ensure full URL
                    if not href.startswith('http'):
                        href = f"https://www.assb.gov.sg{href}"
                    
                    self.standards[std_key] = {
                        'title': title,
                        'url': href,
                        'filename': filename
                    }
        
        # Save to cache
        with open(STANDARDS_CACHE, 'w') as f:
            json.dump(self.standards, f, indent=2)
        
        print(f"Indexed {len(self.standards)} SB-FRS standards.")
    
    def _get_pdf_content(self, standard_key: str) -> Optional[str]:
        """Download and extract text from a standard's PDF."""
        if standard_key not in self.standards:
            return None
        
        standard = self.standards[standard_key]
        
        # Check cache first
        cache_file = PDF_CACHE_DIR / f"{standard_key.replace(' ', '_').replace('-', '_')}.txt"
        if cache_file.exists():
            with open(cache_file, 'r', encoding='utf-8') as f:
                return f.read()
        
        print(f"Downloading {standard_key}...")
        
        try:
            response = requests.get(standard['url'], timeout=60)
            response.raise_for_status()
        except requests.RequestException as e:
            print(f"Error downloading {standard_key}: {e}")
            return None
        
        # Extract text from PDF
        try:
            pdf_reader = PyPDF2.PdfReader(BytesIO(response.content))
            text_content = []
            for page in pdf_reader.pages:
                text = page.extract_text()
                if text:
                    text_content.append(text)
            
            full_text = "\n\n".join(text_content)
            
            # Cache the extracted text
            with open(cache_file, 'w', encoding='utf-8') as f:
                f.write(full_text)
            
            return full_text
        except Exception as e:
            print(f"Error extracting text from {standard_key}: {e}")
            return None
    
    def _identify_relevant_standards(self, question: str) -> list[str]:
        """Use AI to identify which standards are relevant to the question."""
        
        # Create a summary of available standards
        standards_list = "\n".join([
            f"- {key}: {info['title']}" 
            for key, info in sorted(self.standards.items())
        ])
        
        prompt = f"""You are an expert accountant familiar with Singapore Statutory Board Financial Reporting Standards (SB-FRS).

Given the following accounting question, identify which SB-FRS standards are most relevant to answer it.
Return ONLY the standard keys (e.g., "SB-FRS 115", "SB-FRS 2") as a JSON array, ordered by relevance.
Return at most 3 standards.

Available Standards:
{standards_list}

Question: {question}

Return only a JSON array of standard keys, nothing else. Example: ["SB-FRS 115", "SB-FRS 2"]"""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0
            )
            
            result = response.choices[0].message.content.strip()
            # Clean up markdown code blocks if present
            if result.startswith("```"):
                result = re.sub(r'^```(?:json)?\n?', '', result)
                result = re.sub(r'\n?```$', '', result)
            # Parse JSON array
            standards = json.loads(result)
            return [s for s in standards if s in self.standards]
        except json.JSONDecodeError as e:
            print(f"Error parsing JSON response: {e}")
            print(f"Raw response: {result}")
            return []
        except Exception as e:
            print(f"Error identifying relevant standards: {e}")
            return []
    
    def _extract_relevant_sections(self, question: str, standard_key: str, content: str) -> str:
        """Extract the most relevant sections from a standard's content."""
        
        # Truncate content if too long (keep first 50k chars for context)
        max_content = 50000
        if len(content) > max_content:
            content = content[:max_content] + "\n\n[Content truncated...]"
        
        prompt = f"""You are an expert accountant. Extract the most relevant paragraphs and sections from this SB-FRS standard that directly answer the question.

Standard: {standard_key} - {self.standards[standard_key]['title']}

Question: {question}

Standard Content:
{content}

Instructions:
1. Find and quote the specific paragraphs that are most relevant to the question
2. Include paragraph numbers if visible
3. Focus on recognition, measurement, and disclosure requirements
4. Keep the response concise but complete

Provide the relevant extracts with proper citations."""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4.1-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=2000
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"Error extracting sections: {e}")
            return ""
    
    def query(self, question: str) -> str:
        """
        Query the SB-FRS standards to answer an accounting question.
        
        Args:
            question: The accounting question to answer
            
        Returns:
            A comprehensive answer with relevant standard citations
        """
        print(f"\n{'='*60}")
        print(f"Question: {question}")
        print('='*60)
        
        # Step 1: Identify relevant standards
        print("\n📚 Identifying relevant SB-FRS standards...")
        relevant_standards = self._identify_relevant_standards(question)
        
        if not relevant_standards:
            return "Could not identify relevant standards for this question. Please try rephrasing."
        
        print(f"   Found relevant standards: {', '.join(relevant_standards)}")
        
        # Step 2: Get content from relevant standards
        extracts = []
        for std_key in relevant_standards:
            print(f"\n📖 Analyzing {std_key}: {self.standards[std_key]['title']}...")
            content = self._get_pdf_content(std_key)
            if content:
                extract = self._extract_relevant_sections(question, std_key, content)
                if extract:
                    extracts.append(f"### {std_key}: {self.standards[std_key]['title']}\n\n{extract}")
        
        if not extracts:
            return "Could not extract relevant content from the standards."
        
        # Step 3: Synthesize final answer
        print("\n✍️  Synthesizing answer...")
        
        combined_extracts = "\n\n---\n\n".join(extracts)
        
        synthesis_prompt = f"""You are an expert accountant providing guidance based on Singapore Statutory Board Financial Reporting Standards (SB-FRS).

Based on the following extracts from relevant SB-FRS standards, provide a clear, practical answer to the question.

Question: {question}

Relevant Standard Extracts:
{combined_extracts}

Instructions:
1. Provide a clear, direct answer to the question
2. Cite specific paragraph numbers from the standards
3. Include any important recognition, measurement, or disclosure requirements
4. If there are practical examples or guidance, include them
5. Format the response clearly with sections if needed

Provide your answer:"""

        try:
            response = self.client.chat.completions.create(
                model="gpt-4.1-mini",
                messages=[{"role": "user", "content": synthesis_prompt}],
                temperature=0,
                max_tokens=3000
            )
            
            final_answer = response.choices[0].message.content
            
            # Add source references
            sources = "\n\n---\n**Sources:**\n"
            for std_key in relevant_standards:
                sources += f"- [{std_key}: {self.standards[std_key]['title']}]({self.standards[std_key]['url']})\n"
            
            return final_answer + sources
            
        except Exception as e:
            return f"Error synthesizing answer: {e}\n\nRaw extracts:\n{combined_extracts}"
    
    def list_standards(self) -> None:
        """Print all available SB-FRS standards."""
        print("\n📋 Available SB-FRS Standards (Effective 1 January 2025):")
        print("="*60)
        for key, info in sorted(self.standards.items()):
            print(f"  {key}: {info['title']}")
        print(f"\nTotal: {len(self.standards)} standards")
    
    def refresh_index(self) -> None:
        """Force refresh the standards index from the website."""
        if STANDARDS_CACHE.exists():
            STANDARDS_CACHE.unlink()
        self._fetch_standards_index()


def main():
    """Main entry point for the SB-FRS Query Tool."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Query Singapore SB-FRS standards for accounting guidance"
    )
    parser.add_argument(
        "question",
        nargs="?",
        help="The accounting question to answer"
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all available SB-FRS standards"
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Refresh the standards index from the website"
    )
    parser.add_argument(
        "--interactive",
        "-i",
        action="store_true",
        help="Run in interactive mode"
    )
    
    args = parser.parse_args()
    
    tool = SBFRSQueryTool()
    
    if args.refresh:
        tool.refresh_index()
    
    if args.list:
        tool.list_standards()
        return
    
    if args.interactive:
        print("\n🏛️  SB-FRS Query Tool - Interactive Mode")
        print("Type 'quit' to exit, 'list' to see all standards\n")
        
        while True:
            try:
                question = input("\n❓ Your question: ").strip()
                if question.lower() == 'quit':
                    print("Goodbye!")
                    break
                elif question.lower() == 'list':
                    tool.list_standards()
                elif question:
                    answer = tool.query(question)
                    print(f"\n📝 Answer:\n{answer}")
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
    elif args.question:
        answer = tool.query(args.question)
        print(f"\n📝 Answer:\n{answer}")
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

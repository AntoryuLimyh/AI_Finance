"""
SB-FRS Query Tool - Streamlit Web Interface
A user-friendly interface for querying Singapore SB-FRS standards.
Features:
- OpenAI model selection
- Token usage tracking and display
- Interactive Q&A interface
"""

import os
import re
import json
from pathlib import Path
from typing import Optional
from io import BytesIO
from dataclasses import dataclass, field

import streamlit as st
import requests
from bs4 import BeautifulSoup
import PyPDF2
from openai import OpenAI
from dotenv import load_dotenv

# Load environment variables
load_dotenv(Path(__file__).parent.parent / ".env")
load_dotenv()

# Configuration
ASSB_URL = "https://www.assb.gov.sg/pronouncements/sb-frs/sb-frs-effective-as-at-1-january-2025/"
CACHE_DIR = Path(__file__).parent / "cache"
STANDARDS_CACHE = CACHE_DIR / "standards_index.json"
PDF_CACHE_DIR = CACHE_DIR / "pdfs"

# Default model
DEFAULT_MODEL = "gpt-4.1-mini"


@dataclass
class TokenUsage:
    """Track token usage across API calls."""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    calls: int = 0
    
    def add(self, usage):
        """Add usage from an API response."""
        self.prompt_tokens += usage.prompt_tokens
        self.completion_tokens += usage.completion_tokens
        self.total_tokens += usage.total_tokens
        self.calls += 1
    
    def reset(self):
        """Reset all counters."""
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.calls = 0
    
    def estimate_cost(self, model: str) -> float:
        """Estimate cost in USD based on model pricing (approximate)."""
        # Approximate pricing - uses general estimates since exact pricing varies
        # Users should check OpenAI pricing page for exact costs
        if "gpt-4" in model.lower() or "gpt-4.1" in model.lower():
            if "mini" in model.lower():
                input_rate, output_rate = 0.40, 1.60  # per 1M tokens
            else:
                input_rate, output_rate = 2.50, 10.00
        elif "o1" in model.lower():
            input_rate, output_rate = 15.00, 60.00
        else:
            input_rate, output_rate = 0.50, 1.50  # default/gpt-3.5
        
        input_cost = (self.prompt_tokens / 1_000_000) * input_rate
        output_cost = (self.completion_tokens / 1_000_000) * output_rate
        return input_cost + output_cost


class SBFRSQueryTool:
    """Tool to query SB-FRS standards for accounting guidance."""
    
    def __init__(self, api_key: str, model: str = "gpt-4.1-mini"):
        """Initialize the query tool."""
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.standards = {}
        self.token_usage = TokenUsage()
        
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
        else:
            self._fetch_standards_index()
    
    def _fetch_standards_index(self):
        """Fetch and parse the SB-FRS standards index from ASSB website."""
        try:
            response = requests.get(ASSB_URL, timeout=30)
            response.raise_for_status()
        except requests.RequestException as e:
            st.error(f"Error fetching standards index: {e}")
            return
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        for link in soup.find_all('a', href=True):
            href = link['href']
            if '.pdf' in href.lower() and 'SB_FRS' in href:
                filename = href.split('/')[-1]
                
                if '_IG_' in filename or '_IE_' in filename:
                    continue
                
                match = re.search(r'SB_FRS_(\d+|Conceptual_Framework|Preface)', filename)
                if match:
                    std_ref = match.group(1)
                    if std_ref == 'Conceptual_Framework':
                        std_key = 'SB-FRS Conceptual Framework'
                    elif std_ref == 'Preface':
                        std_key = 'Preface'
                    else:
                        std_key = f'SB-FRS {std_ref}'
                    
                    title = link.get_text(strip=True)
                    if not title or title in ['IG', 'IE', 'IE & IG', '-']:
                        continue
                    
                    if not href.startswith('http'):
                        href = f"https://www.assb.gov.sg{href}"
                    
                    self.standards[std_key] = {
                        'title': title,
                        'url': href,
                        'filename': filename
                    }
        
        with open(STANDARDS_CACHE, 'w') as f:
            json.dump(self.standards, f, indent=2)
    
    def _get_pdf_content(self, standard_key: str) -> Optional[str]:
        """Download and extract text from a standard's PDF."""
        if standard_key not in self.standards:
            return None
        
        standard = self.standards[standard_key]
        safe_name = standard_key.replace(' ', '_').replace('-', '_')
        cache_file = PDF_CACHE_DIR / f"{safe_name}.txt"
        
        if cache_file.exists():
            with open(cache_file, 'r', encoding='utf-8') as f:
                return f.read()
        
        try:
            response = requests.get(standard['url'], timeout=60)
            response.raise_for_status()
        except requests.RequestException as e:
            return None
        
        try:
            pdf_reader = PyPDF2.PdfReader(BytesIO(response.content))
            text_content = []
            for page in pdf_reader.pages:
                text = page.extract_text()
                if text:
                    text_content.append(text)
            
            full_text = "\n\n".join(text_content)
            
            with open(cache_file, 'w', encoding='utf-8') as f:
                f.write(full_text)
            
            return full_text
        except Exception as e:
            return None
    
    def _call_openai(self, messages: list, max_tokens: int = 2000) -> tuple[str, dict]:
        """Call OpenAI API and track token usage."""
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0,
            max_tokens=max_tokens
        )
        
        # Track token usage
        self.token_usage.add(response.usage)
        
        return response.choices[0].message.content, {
            "prompt_tokens": response.usage.prompt_tokens,
            "completion_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens
        }
    
    def _identify_relevant_standards(self, question: str) -> list[str]:
        """Use AI to identify which standards are relevant to the question."""
        standards_list = "\n".join([
            f"- {key}: {info['title']}" 
            for key, info in sorted(self.standards.items())
        ])
        
        prompt = f"""You are an expert accountant familiar with Singapore SB-FRS standards.

Given the following accounting question, identify which SB-FRS standards are most relevant.
Return ONLY the standard keys as a JSON array, ordered by relevance.
Return at most 3 standards.

Available Standards:
{standards_list}

Question: {question}

Return only a JSON array of standard keys, nothing else. Example: ["SB-FRS 115", "SB-FRS 2"]"""

        try:
            result, _ = self._call_openai(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200
            )
            
            result = result.strip()
            if result.startswith("```"):
                result = re.sub(r'^```(?:json)?\n?', '', result)
                result = re.sub(r'\n?```$', '', result)
            
            standards = json.loads(result)
            return [s for s in standards if s in self.standards]
        except Exception as e:
            st.error(f"Error identifying standards: {e}")
            return []
    
    def _extract_relevant_sections(self, question: str, standard_key: str, content: str) -> str:
        """Extract the most relevant sections from a standard's content."""
        max_content = 50000
        if len(content) > max_content:
            content = content[:max_content] + "\n\n[Content truncated...]"
        
        prompt = f"""You are an expert accountant. Extract the most relevant paragraphs 
from this SB-FRS standard that directly answer the question.

Standard: {standard_key} - {self.standards[standard_key]['title']}

Question: {question}

Standard Content:
{content}

Instructions:
1. Find and quote the specific paragraphs that are most relevant
2. Include paragraph numbers if visible
3. Focus on recognition, measurement, and disclosure requirements
4. Keep the response concise but complete

Provide the relevant extracts with proper citations."""

        try:
            result, _ = self._call_openai(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=2000
            )
            return result
        except Exception as e:
            return ""
    
    def query(self, question: str, progress_callback=None) -> tuple[str, list[str]]:
        """
        Query the SB-FRS standards to answer an accounting question.
        
        Returns:
            Tuple of (answer, list of relevant standards)
        """
        # Reset token usage for this query
        self.token_usage.reset()
        
        # Step 1: Identify relevant standards
        if progress_callback:
            progress_callback(0.1, "Identifying relevant standards...")
        
        relevant_standards = self._identify_relevant_standards(question)
        
        if not relevant_standards:
            return "Could not identify relevant standards. Please try rephrasing your question.", []
        
        # Step 2: Get content from relevant standards
        extracts = []
        for i, std_key in enumerate(relevant_standards):
            if progress_callback:
                progress_callback(0.2 + (i * 0.2), f"Analyzing {std_key}...")
            
            content = self._get_pdf_content(std_key)
            if content:
                extract = self._extract_relevant_sections(question, std_key, content)
                if extract:
                    extracts.append(f"### {std_key}: {self.standards[std_key]['title']}\n\n{extract}")
        
        if not extracts:
            return "Could not extract relevant content from the standards.", relevant_standards
        
        # Step 3: Synthesize final answer
        if progress_callback:
            progress_callback(0.8, "Synthesizing answer...")
        
        combined_extracts = "\n\n---\n\n".join(extracts)
        
        synthesis_prompt = f"""You are an expert accountant providing guidance based on 
Singapore Statutory Board Financial Reporting Standards (SB-FRS).

Based on the following extracts from relevant SB-FRS standards, provide a 
clear, practical answer to the question.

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
            final_answer, _ = self._call_openai(
                messages=[{"role": "user", "content": synthesis_prompt}],
                max_tokens=3000
            )
            
            # Add source references
            sources = "\n\n---\n**Sources:**\n"
            for std_key in relevant_standards:
                sources += f"- [{std_key}: {self.standards[std_key]['title']}]({self.standards[std_key]['url']})\n"
            
            if progress_callback:
                progress_callback(1.0, "Complete!")
            
            return final_answer + sources, relevant_standards
            
        except Exception as e:
            return f"Error synthesizing answer: {e}", relevant_standards


def init_session_state():
    """Initialize Streamlit session state."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "total_tokens" not in st.session_state:
        st.session_state.total_tokens = TokenUsage()
    if "query_history" not in st.session_state:
        st.session_state.query_history = []


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="SB-FRS Query Tool",
        page_icon="📚",
        layout="wide"
    )
    
    init_session_state()
    
    # Header
    st.title("📚 SB-FRS Query")
    st.markdown("Query Singapore Statutory Board Financial Reporting Standards with AI")
    
    # Sidebar for settings
    with st.sidebar:
        st.header("⚙️ Settings")
        
        # API Key input
        api_key = st.text_input(
            "OpenAI API Key",
            type="password",
            value=os.getenv("OPENAI_API_KEY", ""),
            help="Enter your OpenAI API key"
        )
        
        if not api_key:
            st.warning("Please enter your OpenAI API key to continue.")
        
        st.divider()
        
        # Model selection - free text input for flexibility with new models
        st.subheader("🤖 Model Selection")
        
        model = st.text_input(
            "OpenAI Model",
            value=DEFAULT_MODEL,
            help="Enter any OpenAI model name (e.g., gpt-4.1-mini, gpt-4o, gpt-4.1, o1-mini, etc.)"
        )
        
        st.caption("💡 Enter any valid OpenAI model name. New models will work automatically.")
        
        st.divider()
        
        # Token usage display
        st.subheader("📊 Token Usage")
        
        if st.session_state.total_tokens.calls > 0:
            usage = st.session_state.total_tokens
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Total Tokens", f"{usage.total_tokens:,}")
                st.metric("API Calls", usage.calls)
            with col2:
                st.metric("Input Tokens", f"{usage.prompt_tokens:,}")
                st.metric("Output Tokens", f"{usage.completion_tokens:,}")
            
            # Estimated cost
            estimated_cost = usage.estimate_cost(model)
            st.metric("Estimated Cost", f"${estimated_cost:.4f}")
            
            if st.button("Reset Token Counter"):
                st.session_state.total_tokens.reset()
                st.rerun()
        else:
            st.info("No tokens used yet")
        
        st.divider()
        
        # Standards list
        st.subheader("📋 Available Standards")
        if api_key:
            try:
                tool = SBFRSQueryTool(api_key, model)
                with st.expander(f"View all {len(tool.standards)} standards"):
                    for key in sorted(tool.standards.keys()):
                        st.caption(f"• {key}: {tool.standards[key]['title']}")
            except Exception as e:
                st.error(f"Error loading standards: {e}")
    
    # Main content area
    if not api_key:
        st.info("👈 Please enter your OpenAI API key in the sidebar to get started.")
        
        # Show example questions
        st.subheader("Example Questions")
        examples = [
            "How do I recognize revenue with trade discounts?",
            "When should I capitalize borrowing costs?",
            "How do I account for government grants?",
            "What are the disclosure requirements for leases?",
            "How do I measure inventory at lower of cost and NRV?",
        ]
        for ex in examples:
            st.markdown(f"• {ex}")
        return
    
    # Query input
    st.subheader("🔍 Ask a Question")
    
    question = st.text_area(
        "Enter your accounting question:",
        placeholder="e.g., How do I recognize revenue with trade discounts?",
        height=100
    )
    
    col1, col2, col3 = st.columns([1, 1, 4])
    with col1:
        submit = st.button("🚀 Search", type="primary", use_container_width=True)
    with col2:
        clear = st.button("🗑️ Clear", use_container_width=True)
    
    if clear:
        st.session_state.messages = []
        st.session_state.query_history = []
        st.rerun()
    
    if submit and question:
        try:
            tool = SBFRSQueryTool(api_key, model)
            
            # Progress bar
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            def update_progress(value, text):
                progress_bar.progress(value)
                status_text.text(text)
            
            # Run query
            with st.spinner("Processing your question..."):
                answer, standards = tool.query(question, update_progress)
            
            # Clear progress
            progress_bar.empty()
            status_text.empty()
            
            # Update session state
            st.session_state.total_tokens.prompt_tokens += tool.token_usage.prompt_tokens
            st.session_state.total_tokens.completion_tokens += tool.token_usage.completion_tokens
            st.session_state.total_tokens.total_tokens += tool.token_usage.total_tokens
            st.session_state.total_tokens.calls += tool.token_usage.calls
            
            # Store in history
            st.session_state.query_history.append({
                "question": question,
                "answer": answer,
                "standards": standards,
                "model": model,
                "tokens": tool.token_usage.total_tokens
            })
            
            # Display results
            st.divider()
            
            # Token usage for this query
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Tokens Used", f"{tool.token_usage.total_tokens:,}")
            with col2:
                st.metric("Input", f"{tool.token_usage.prompt_tokens:,}")
            with col3:
                st.metric("Output", f"{tool.token_usage.completion_tokens:,}")
            with col4:
                cost = tool.token_usage.estimate_cost(model)
                st.metric("Cost", f"${cost:.4f}")
            
            st.divider()
            
            # Standards found
            if standards:
                st.subheader("📚 Relevant Standards")
                cols = st.columns(len(standards))
                for i, std in enumerate(standards):
                    with cols[i]:
                        st.info(f"**{std}**")
            
            # Answer
            st.subheader("📝 Answer")
            st.markdown(answer)
            
        except Exception as e:
            st.error(f"Error: {e}")
    
    # Query history
    if st.session_state.query_history:
        st.divider()
        st.subheader("📜 Query History")
        
        for i, item in enumerate(reversed(st.session_state.query_history)):
            with st.expander(f"Q{len(st.session_state.query_history) - i}: {item['question'][:50]}..."):
                st.caption(f"Model: {item['model']} | Tokens: {item['tokens']:,}")
                st.markdown(item['answer'])


if __name__ == "__main__":
    main()

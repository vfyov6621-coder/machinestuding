#!/usr/bin/env python3
"""
Physics Tutor AI System
This program creates an AI that learns physics from provided sources
and can answer physics questions based on learned material.
"""

import os
import sys
import json
import requests
from urllib.parse import urlparse
from pathlib import Path
import fitz  # PyMuPDF for PDF handling
from bs4 import BeautifulSoup
import openai
from PIL import Image
import pytesseract
import numpy as np


class PhysicsTutorAI:
    def __init__(self):
        """Initialize the Physics Tutor AI system."""
        self.knowledge_base = []
        self.sources = []
        self.model = "gpt-3.5-turbo"  # Default model
        
        # Initialize OpenAI API key (you would need to set this)
        # openai.api_key = os.getenv("OPENAI_API_KEY")
        
        print("Physics Tutor AI initialized!")
        print("Ready to learn from physics materials and answer questions.")
    
    def add_source(self, source_path):
        """
        Add a source (URL, file, or directory) to the knowledge base.
        
        Args:
            source_path (str): Path to file, directory, or URL
        """
        if source_path.startswith(('http://', 'https://')):
            # Handle URL
            self._process_url(source_path)
        elif os.path.isdir(source_path):
            # Handle directory
            self._process_directory(source_path)
        elif os.path.isfile(source_path):
            # Handle single file
            self._process_file(source_path)
        else:
            print(f"Error: {source_path} is not a valid file, directory, or URL")
            return False
        
        return True
    
    def _process_url(self, url):
        """Process content from a URL."""
        try:
            response = requests.get(url)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'html.parser')
            
            # Extract text content
            text_content = soup.get_text()
            
            # Clean up the text
            clean_text = ' '.join(text_content.split())
            
            self.knowledge_base.append({
                'source': url,
                'content': clean_text,
                'type': 'webpage'
            })
            
            self.sources.append(url)
            print(f"Added webpage content from {url}")
            
        except Exception as e:
            print(f"Error processing URL {url}: {str(e)}")
    
    def _process_directory(self, directory_path):
        """Process all supported files in a directory."""
        path = Path(directory_path)
        
        for file_path in path.rglob('*'):
            if file_path.is_file():
                self._process_file(str(file_path))
    
    def _process_file(self, file_path):
        """Process a single file based on its extension."""
        file_ext = Path(file_path).suffix.lower()
        
        if file_ext == '.pdf':
            self._process_pdf(file_path)
        elif file_ext in ['.txt', '.md']:
            self._process_text_file(file_path)
        elif file_ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
            self._process_image_file(file_path)
        else:
            print(f"Unsupported file type: {file_ext} for {file_path}")
    
    def _process_pdf(self, pdf_path):
        """Process a PDF file."""
        try:
            doc = fitz.open(pdf_path)
            text_content = ""
            
            for page_num in range(doc.page_count):
                page = doc.load_page(page_num)
                text_content += page.get_text()
            
            doc.close()
            
            self.knowledge_base.append({
                'source': pdf_path,
                'content': text_content,
                'type': 'pdf'
            })
            
            self.sources.append(pdf_path)
            print(f"Added PDF content from {pdf_path}")
            
        except Exception as e:
            print(f"Error processing PDF {pdf_path}: {str(e)}")
    
    def _process_text_file(self, txt_path):
        """Process a text file."""
        try:
            with open(txt_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            self.knowledge_base.append({
                'source': txt_path,
                'content': content,
                'type': 'text'
            })
            
            self.sources.append(txt_path)
            print(f"Added text content from {txt_path}")
            
        except Exception as e:
            print(f"Error processing text file {txt_path}: {str(e)}")
    
    def _process_image_file(self, img_path):
        """Process an image file using OCR."""
        try:
            image = Image.open(img_path)
            text_content = pytesseract.image_to_string(image)
            
            self.knowledge_base.append({
                'source': img_path,
                'content': text_content,
                'type': 'image'
            })
            
            self.sources.append(img_path)
            print(f"Added OCR content from {img_path}")
            
        except Exception as e:
            print(f"Error processing image file {img_path}: {str(e)}")
    
    def query(self, question, attached_files=None):
        """
        Query the AI with a physics question.
        
        Args:
            question (str): The physics question to ask
            attached_files (list): List of file paths to include with the query
        
        Returns:
            str: The AI's response
        """
        # Prepare context from knowledge base
        context = self._build_context(question)
        
        # Include attached files if provided
        if attached_files:
            for file_path in attached_files:
                context += f"\n\nAdditional information from attached file {file_path}: "
                context += self._extract_content_from_file(file_path)
        
        # Generate response using AI
        response = self._generate_response(context, question)
        
        return response
    
    def _build_context(self, question):
        """Build context from the knowledge base relevant to the question."""
        # For simplicity, we'll include all knowledge base content
        # In a real implementation, you'd want to implement similarity search
        context = ""
        
        for item in self.knowledge_base:
            context += f"\n\nFrom {item['source']} ({item['type']}):\n{item['content'][:10000]}"
            # Limit to 10k characters per source to avoid token limits
        
        return context
    
    def _extract_content_from_file(self, file_path):
        """Extract content from a file (for attached files)."""
        file_ext = Path(file_path).suffix.lower()
        
        if file_ext == '.pdf':
            doc = fitz.open(file_path)
            text_content = ""
            for page_num in range(min(3, doc.page_count)):  # Only first 3 pages
                page = doc.load_page(page_num)
                text_content += page.get_text()
            doc.close()
            return text_content
        elif file_ext in ['.txt', '.md']:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()[:5000]  # Limit to 5k chars
        elif file_ext in ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']:
            image = Image.open(file_path)
            return pytesseract.image_to_string(image)
        else:
            return f"Could not extract content from unsupported file type: {file_ext}"
    
    def _generate_response(self, context, question):
        """Generate a response using AI model."""
        # In a real implementation, you would use an LLM API here
        # For demonstration purposes, I'll return a placeholder response
        # showing how this would work
        
        prompt = f"""
        You are a physics tutor AI. Based on the following physics materials, please answer the student's question.
        
        PHYSICS MATERIALS:
        {context}
        
        STUDENT QUESTION:
        {question}
        
        Please provide a clear, detailed explanation with any relevant physics formulas, principles, and step-by-step solution if applicable.
        """
        
        # Placeholder response - in a real implementation, you would call an LLM API
        return f"""
        [PHYSICS TUTOR AI RESPONSE]
        
        Thank you for your physics question: "{question}"
        
        I've analyzed the physics materials you've provided, which include:
        {len(self.knowledge_base)} sources covering various physics topics.
        
        Based on the materials, here's my response:
        
        [DETAILED PHYSICS SOLUTION WOULD APPEAR HERE]
        
        The solution would include relevant physics principles, formulas, and step-by-step calculations based on the knowledge base built from your provided sources.
        
        Sources referenced in my response:
        {chr(10).join([f"- {src}" for src in self.sources[:5]]) + ("..." if len(self.sources) > 5 else "")}
        """
    
    def list_sources(self):
        """List all sources in the knowledge base."""
        if not self.sources:
            print("No sources added yet.")
        else:
            print(f"Knowledge base contains {len(self.sources)} sources:")
            for i, source in enumerate(self.sources, 1):
                print(f"{i}. {source}")
    
    def clear_knowledge_base(self):
        """Clear the knowledge base."""
        self.knowledge_base = []
        self.sources = []
        print("Knowledge base cleared.")


def main():
    """Main function to run the Physics Tutor AI console interface."""
    ai = PhysicsTutorAI()
    
    print("\n" + "="*60)
    print("PHYSICS TUTOR AI SYSTEM")
    print("="*60)
    print("Commands:")
    print("  ADD <path/url>     - Add learning material (file, directory, or URL)")
    print("  QUERY <text>       - Ask a physics question")
    print("  LIST               - List all learning sources")
    print("  CLEAR              - Clear knowledge base")
    print("  ATTACH <file>      - Attach file to next query (use before QUERY)")
    print("  EXIT               - Exit the program")
    print("="*60)
    
    attached_files = []
    
    while True:
        try:
            command = input("\n>>> ").strip()
            
            if not command:
                continue
                
            parts = command.split(' ', 1)
            cmd = parts[0].upper()
            
            if cmd == "EXIT":
                print("Goodbye! Thanks for using Physics Tutor AI.")
                break
            elif cmd == "LIST":
                ai.list_sources()
            elif cmd == "CLEAR":
                ai.clear_knowledge_base()
            elif cmd == "ATTACH" and len(parts) > 1:
                file_path = parts[1]
                if os.path.exists(file_path):
                    attached_files.append(file_path)
                    print(f"File '{file_path}' attached. It will be included in the next query.")
                else:
                    print(f"Error: File '{file_path}' does not exist.")
            elif cmd == "ADD" and len(parts) > 1:
                source_path = parts[1]
                success = ai.add_source(source_path)
                if success:
                    print(f"Successfully added: {source_path}")
            elif cmd == "QUERY" and len(parts) > 1:
                question = parts[1]
                
                print("\nProcessing your question...")
                response = ai.query(question, attached_files)
                print("\n" + "="*60)
                print("ANSWER FROM PHYSICS TUTOR AI:")
                print("="*60)
                print(response)
                print("="*60)
                
                # Clear attached files after query
                attached_files = []
            else:
                print("Invalid command. Type HELP for available commands.")
                
        except KeyboardInterrupt:
            print("\n\nGoodbye! Thanks for using Physics Tutor AI.")
            break
        except Exception as e:
            print(f"An error occurred: {str(e)}")


if __name__ == "__main__":
    main()
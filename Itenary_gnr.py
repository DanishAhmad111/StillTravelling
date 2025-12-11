# stilltraveling_improved.py
import os
import sys
from typing import Dict, List, Optional, Tuple
from dotenv import load_dotenv
from langchain.chains import LLMChain
from langchain.memory import ConversationSummaryMemory
from langchain.prompts import PromptTemplate
from langchain_groq import ChatGroq

# Load environment variables
load_dotenv()


class TravelPlanner:
    """A travel planning assistant using LangChain and Groq."""
    
    def __init__(self, api_key: Optional[str] = None):
        """Initialize the travel planner with LLM and memory."""
        self.groq_api_key = api_key or os.getenv('GROQ_API_KEY')
        
        if not self.groq_api_key:
            raise ValueError(
                "❌ GROQ_API_KEY not found. Please set it in the .env file or pass it directly.\n"
                "Get your API key from: https://console.groq.com/keys"
            )
            
        try:
            self.llm = ChatGroq(
                api_key=self.groq_api_key,
                model_name="llama-3.3-70b-versatile",
                temperature=0.0 
            )
            
            self.memory = ConversationSummaryMemory(
                llm=self.llm,
                memory_key="chat_history",
                return_messages=True
            )
            
            self.chain = self._setup_chain()
            
        except Exception as e:
            error_msg = str(e).lower()
            if "invalid api key" in error_msg:
                raise ValueError(
                    " Invalid API key. Please check your GROQ_API_KEY and try again.\n"
                    "Get a valid key from: https://console.groq.com/keys"
                ) from e
            elif "rate limit" in error_msg:
                raise RuntimeError(
                    " API rate limit exceeded. Please try again later or check your Groq account limits."
                ) from e
            else:
                raise RuntimeError(
                    f"Failed to initialize TravelPlanner: {str(e)}"
                ) from e
    
    def _setup_chain(self) -> LLMChain:
        """Set up the conversation chain with prompt template."""
        try:
            prompt = PromptTemplate(
                input_variables=["chat_history", "input"],
                template="""You are a helpful travel planning assistant. 
The following is a conversation between a human and an AI.
Current conversation:
{chat_history}
Human: {input}
AI:"""
            )
            
            return LLMChain(
                llm=self.llm,
                prompt=prompt,
                memory=self.memory,
                verbose=False
            )
        except Exception as e:
            raise RuntimeError(f"Failed to set up conversation chain: {str(e)}") from e

    def _extract_text_from_response(self, response) -> str:
       
        try:
            if isinstance(response, dict):
                
                if 'text' in response and isinstance(response['text'], str):
                    return response['text'].strip()
                if 'output' in response and isinstance(response['output'], str):
                    return response['output'].strip()
            
            if hasattr(response, 'generations'):
                gens = getattr(response, 'generations')
                if gens and isinstance(gens, (list, tuple)) and gens[0]:
                    first = gens[0][0]
                    
                    text = getattr(first, 'text', None) or getattr(first, 'generation', None)
                    if isinstance(text, str):
                        return text.strip()
            
            return str(response).strip()
        except Exception:
            return str(response).strip()

    def validate_input_with_llm(self, field_name: str, value: str, max_retries: int = 2) -> Tuple[bool, Optional[str]]:
        """
        Validate a single user input by asking the LLM to evaluate it.

        Returns (is_valid: bool, reason: Optional[str]).
        If invalid, reason contains LLM-provided explanation.
        """
    
        validator_prompt = (
            f"Validate this user input for the field '{field_name}':\n"
            f"Input: \"{value}\"\n\n"
            "If the input is acceptable and unambiguous for using in a travel planner, "
            "reply exactly with: VALID\n\n"
            "If it's invalid, ambiguous, or clearly wrong for this field reply exactly with: "
            "INVALID: <brief reason why it's invalid and what the user should correct or provide>\n\n"
            "Examples (do not print these examples in your reply):\n"
            "- VALID\n"
            "- INVALID: Duration must be a number of days like '5' or '7', not 'next week'.\n"
        )

       
        attempt = 0
        while attempt <= max_retries:
            attempt += 1
            
            raw = self.chain.invoke({"input": validator_prompt})
            text = self._extract_text_from_response(raw).strip()
            lower = text.lower()
            
            if lower == "valid":
                return True, None
            if lower.startswith("invalid:") or "invalid" in lower or "not valid" in lower or "unclear" in lower or "ambiguous" in lower:
                
                reason = text.split(":", 1)[1].strip() if ":" in text else text
                return False, reason or "Input judged invalid by validator."
           
            if attempt <= max_retries:
                continue
            
            return True, None

    def get_travel_plan(self, destination: str, duration: str, 
                        budget: str, interests: List[str]) -> str:
        
        try:
            prompt = f"""
Create a detailed {duration}-day travel itinerary for {destination} 
with a budget of {budget}. 
Interests: {', '.join(interests) if interests else 'Not specified'}.
Include activities, dining, and accommodation suggestions.
Format the response with clear sections and emojis.
"""
            print("\n Generating your travel plan...")
            response = self.chain.invoke({"input": prompt})
            return self._extract_text_from_response(response)
            
        except Exception as e:
            raise RuntimeError(f"Failed to generate travel plan: {str(e)}") from e


def get_user_input(prompt: str, required: bool = True) -> str:
    
    while True:
        try:
            value = input(prompt).strip()
        except EOFError:
           
            value = ""
        if value or not required:
            return value
        print(" This field is required. Please try again.")


def ask_and_validate(planner: TravelPlanner, field_name: str, prompt_text: str, required: bool = True) -> str:
    
    while True:
        value = get_user_input(prompt_text, required=required)
        if not value and not required:
            return value  # empty allowed

        try:
            is_valid, reason = planner.validate_input_with_llm(field_name, value)
        except Exception as e:
            
            print(f" Validation failed due to an error: {e}. Accepting input locally.")
            return value

        if is_valid:
            return value
        else:
           
            print(f" Input rejected by validator: {reason}")
            print("Please correct the input and try again.\n")


def main(api_key: Optional[str] = None):
    """Main function to run the travel planner."""
    print("\n" + "="*50)
    print(" Welcome to StillTraveling - Your AI Travel Planner ")
    print("="*50)
    
    try:
        
        try:
            planner = TravelPlanner(api_key=api_key)
        except ValueError as ve:
            print(f"\n{str(ve)}")
            print("\nYou can also set the API key when running the script:")
            print("  python stilltraveling_improved.py --api-key YOUR_API_KEY_HERE")
            return
        except Exception as e:
            print(f"\n Error initializing travel planner: {str(e)}")
            return

        print("\nLet's plan your perfect trip! (Press Ctrl+C at any time to exit)\n")
        
        
        destination = ask_and_validate(planner, "destination", " Where would you like to go? ")
        duration = ask_and_validate(planner, "duration", " How many days will you be traveling? (e.g., 5) ")
        budget = ask_and_validate(planner, "budget", " What's your total budget for the trip? (e.g., $1000) ")
        
        print("\n What are your main interests? (e.g., beaches, hiking, museums)")
        interests_input = ask_and_validate(planner, "interests", "   Enter interests separated by commas (or press Enter to skip): ", required=False)
        interests = [i.strip() for i in interests_input.split(",")] if interests_input else []

       
        try:
            plan = planner.get_travel_plan(destination, duration, budget, interests)
            print("\n" + "="*50)
            print(" YOUR TRAVEL ITINERARY ")
            print("="*50)
            print(plan)
            print("="*50)
            
    
            while True:
                question = input("\n Ask me anything else about your trip (or type 'exit' to quit): ").strip()
                if question.lower() in ['exit', 'quit', 'q']:
                    break
                if not question:
                    continue
                    
                try:
                    response = planner.chain.invoke({"input": question})
                    resp_text = planner._extract_text_from_response(response)

                    if resp_text.lower().startswith("invalid"):
                        print(" The assistant indicates your question is unclear or invalid. Please rephrase.")
                        continue
                    print(f"\n {resp_text}")
                except Exception as e:
                    print(f"\n Error getting response: {str(e)}")
            
        except KeyboardInterrupt:
            print("\n Exiting as requested...")
        except Exception as e:
            print(f"\n Error generating travel plan: {str(e)}")
            print("\nPlease try again with different parameters or check your internet connection.")
            
    except Exception as e:
        print(f"\n An unexpected error occurred: {str(e)}")
        print("\nPlease try again or contact support if the issue persists.")
    finally:
        print("\n" + "="*50)
        print("Thank you for using StillTraveling! Safe travels! ✈️")
        print("="*50)


if __name__ == "__main__":
    import argparse
    
    
    parser = argparse.ArgumentParser(description='AI Travel Planner')
    parser.add_argument('--api-key', type=str, help='Your Groq API key')
    args = parser.parse_args()
    
    main(api_key=args.api_key)

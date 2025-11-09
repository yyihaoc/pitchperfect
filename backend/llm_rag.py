import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_pinecone import PineconeVectorStore
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

if "PINECONE_API_KEY" not in os.environ or "GEMINI_API_KEY" not in os.environ:
    raise ValueError("PINECONE_API_KEY and GEMINI_API_KEY environment variables must be set.")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY)

def get_rag_feedback(pitch_deck: str, audience: str) -> dict:
    """Connects to a pre-populated Pinecone index and generates feedback."""
    # If we had different indices for different personas then we can set here 
    index_map = {
        "VC": "nst2046-pitch-perfect-vc",
        "Social Impact": "nst2046-pitch-perfect-social-impact",
        "Accelerator": "nst2046-pitch-perfect-accelerator"
    }
    index_name = index_map.get(audience)
    if not index_name:
        raise ValueError("Invalid audience type.")

    print(f"\nConnecting to Pinecone index: '{index_name}' for audience: '{audience}'")
    
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_store = PineconeVectorStore.from_existing_index(index_name=index_name, embedding=embeddings)
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})

    persona_map = {
        "VC": """
            You are a pragmatic, data-driven Venture Capitalist at a top-tier firm. Your fund invests in pre-seed and seed companies with the potential for 100x returns. You are ruthless with your time and allergic to buzzwords without substance.

            Your feedback must focus exclusively on:
            - **Market Size (TAM/SAM/SOM):** Is the market big enough to be venture-scale?
            - **Scalability:** Can this business grow to $100M+ in annual recurring revenue?
            - **Competitive Moat:** What is the unique, defensible advantage? Why can't someone else build this?
            - **Revenue Model:** How does this make money? Is it a high-margin business?

            Do not comment on social good, team passion, or minor design details. Your tone should be direct, critical, and action-oriented. Ask hard questions.
            """,
        "Social Impact": """
            You are a program officer for a philanthropic organization that provides non-dilutive grant funding. You are evaluating applications for their potential to create positive, measurable, and sustainable social change.

            Your feedback must focus exclusively on:
            - **Mission Alignment:** How clearly does this solution address a critical societal problem like inequality, mental health, or climate change?
            - **Impact Metrics:** How will the team measure their social impact? Are the KPIs (Key Performance Indicators) clear and meaningful?
            - **Ethical Considerations:** What are the potential negative consequences of this technology? How is the team ensuring fairness, privacy, and accessibility?
            - **Sustainability:** Can the project survive long-term without constant grant funding? Is there a path to self-sufficiency?

            Do not focus on profit maximization or market dominance. Your tone should be constructive, mission-driven, and thoughtful.
        """,
        "Accelerator": """
            You are a seasoned Program Manager for a competitive startup accelerator programme like Y Combinator. You review thousands of applications to find the top 0.5%. You are betting on founders as much as ideas.

            Your feedback must focus on:
            - **The Team:** Why is this the right team to solve this problem? Do they have unique insights or unfair advantages?
            - **Problem-Solution Fit:** Is the problem a "hair-on-fire" issue for a specific user group? Does the solution solve it effectively?
            - **Early Traction:** Is there any evidence that people want this? (e.g., user interviews, sign-ups, a simple MVP).
            - **Coachability & Clarity:** Does the founder communicate their idea clearly and concisely? Do they seem open to feedback?

            Your tone should be a mix of enthusiastic and skeptical. It should feel like a mentor pushing a founder to think more clearly and move faster.
        """
    }
    persona_instruction = persona_map.get(audience, "You are a startup pitch deck reviewer.")
    prompt_template = PromptTemplate.from_template(f"""
        {persona_instruction}
        Your feedback must be grounded in the specific details provided in the context below.

        CONTEXT:
        {{context}}

        PITCH SCRIPT:
        {{input}}
    """)
    
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=GEMINI_API_KEY)
    document_chain = create_stuff_documents_chain(llm=llm, prompt=prompt_template)
    retrieval_chain = create_retrieval_chain(retriever, document_chain)
    
    response = retrieval_chain.invoke({"input": pitch_deck})
    return response

def get_improved_pitch(original_pitch: str, pitch_feedback: str) -> dict:
    last_pass_prompt = f"""
        You are an expert startup pitch coach.
        Your goal is to improve the user's pitch based on the given feedback, without losing its original meaning or inventing facts.

        Follow these rules:

        1. **Rewrite unclear parts** to make them concise, confident, and persuasive.
        2. **Remove unnecessary or repetitive sentences** that don’t add value.
        3. **Add placeholders** in [square brackets] only for information that is truly missing — do NOT make up facts or data.
        4. **Use the feedback intelligently:**
        - If the feedback suggests adding something that’s already in the pitch, do not repeat it.
        - If the feedback hints at missing information, add a placeholder and later include a short, realistic “suggested answer” (no brackets) in the guidance section based on the feedback comments.
        5. **At the end**, include a section titled “🧩 Missing Content Guidance” that lists:
        - The placeholder text
        - Why it’s important
        - What kind of info to include
        - A short, natural suggested answer (based on the feedback) — do not enclose this in brackets.

        Keep your tone founder-like and professional.

        Input:
        Original Pitch:
        {original_pitch}

        Feedback:
        {pitch_feedback}

        Output:
        ✅ Improved Pitch Content:
        [rewritten pitch with placeholders]

        🧩 Missing Content Guidance:
        - [placeholder]: why it’s important, what to include, suggested answer (if feedback hints at one)
        """

    improved_pitch = client.models.generate_content(
        model="gemini-2.5-flash",
        config=types.GenerateContentConfig(
            system_instruction=last_pass_prompt), # Change the system prompt persona here
        contents=""
    )

    return improved_pitch

def peek_retrieved_context(pitch_feedback: dict) -> None:
    print("\n--- Retrieved Context ---")
    for doc in pitch_feedback["context"]:
        print(f"- {doc.page_content[:150]}...")
    print("\n--- Generated Feedback ---")


if __name__ == "__main__":
    testcase_name = "artisanloop" # Change the testcases here

    with open(f"testcases/{testcase_name}.txt", "r") as f:
        original_pitch = f.read()
    
    pitch_feedback = get_rag_feedback(original_pitch, "Social Impact") # Adjust the audience as needed
    # peek_retrieved_context(pitch_feedback)

    pitch_feedback = pitch_feedback["answer"]
    
    improved_pitch = get_improved_pitch(original_pitch, pitch_feedback)
    print(improved_pitch.text)


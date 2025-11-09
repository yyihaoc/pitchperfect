import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_pinecone import PineconeVectorStore
from langchain_tavily import TavilySearch
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

if "PINECONE_API_KEY" not in os.environ or "GEMINI_API_KEY" not in os.environ or "TAVILY_API_KEY" not in os.environ:
    raise ValueError("PINECONE_API_KEY, GEMINI_API_KEY, TAVILY_API_KEY environment variables must be set.")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY)

grounding_tool = types.Tool(
    google_search=types.GoogleSearch()
)

def get_refined_search_result(pitch_deck: str, audience: str) -> list[str]:
    """Generate search queries and obtain search answers"""
    persona_query_map = {
        "VC": """
            You are a pragmatic VC preparing due diligence on a startup.
            Based on the PITCH below, write 3-4 short web search queries (one per line)
            to fact-check key points about:
            - Market size & growth (TAM/SAM/SOM, region)
            - Scalability (growth rates, CAC/LTV, channels)
            - Moat (competitors, patents, switching costs)
            - Revenue model (pricing, margins, comps)
            Prefer data from year 2025 and 2024.

            Only return the questions separated by newline.

            PITCH:
            {pitch}
        """,

        "Social Impact": """
            You are a grant evaluator validating a project’s social impact.
            From the PITCH below, write 3-4 concise web queries to find:
            - Data or reports on the target issue
            - Proven impact metrics or KPIs
            - Ethical or equity risks of similar tech
            - Sustainable or hybrid funding models
            Prefer credible NGO, gov, or academic sources, and recent data from 2025, 2024.

            Only return the questions separated by newline.

            PITCH:
            {pitch}
        """,

        "Accelerator": """
            You are a startup-accelerator manager researching an applicant.
            Using the PITCH below, generate 3-4 focused web queries about:
            - Founders’ background or prior work
            - Problem validation or pilot traction
            - Early user or investor interest
            - Market size and competitors
            Keep each query ~10–15 words and aim for recent 2024, 2025 info.

            Only return the questions separated by newline.

            PITCH:
            {pitch}
        """
    }
    persona_query = persona_query_map.get(audience, "You are a startup analyst. From the PITCH, write 5–7 recent, specific web queries.\n\nPITCH:\n{pitch}")

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=GEMINI_API_KEY)
    prompt = ChatPromptTemplate.from_template(persona_query)
    questions = (prompt | llm).invoke({"pitch": pitch_deck}).content
    questions = questions.split("\n")

    tool = TavilySearch(
        topic="general",
        include_answer="advanced",
    )
    
    answers = []
    for question in questions:
        result = tool.invoke({"query": question})
        ans = result.get("answer")
        answers.append(ans)
    return answers


def get_rag_feedback_with_search(pitch_deck: str, audience: str, on_update=None) -> dict:
    """Search online to obtain live data and connects to a pre-populated Pinecone index to generate feedback."""
    on_update("Scouring the Internet for relevant information...", "")
    search_results = get_refined_search_result(pitch_deck, audience)

    on_update("Retrieving from databases...", "")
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

        SUPPLEMENT INFORMATION:
        {{search_results}}

        PITCH SCRIPT:
        {{input}}
    """)
    
    on_update("Combining the information...", "")
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=GEMINI_API_KEY)
    document_chain = create_stuff_documents_chain(llm=llm, prompt=prompt_template)
    retrieval_chain = create_retrieval_chain(retriever, document_chain)
    
    on_update("Calling the chain...", "")
    response = retrieval_chain.invoke({"input": pitch_deck, "search_results": search_results})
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

def entry(input: str, audience: str, on_update=None) -> str:
    if not input.strip() or not audience.strip():
        raise Exception("Invalid input. Please ensure that the input has meaningful content")
    
    original_pitch = input.strip()
    audience = audience.strip()
    pitch_feedback = get_rag_feedback_with_search(original_pitch, audience, on_update)

    pitch_feedback = pitch_feedback["answer"]

    on_update("Generating the final result...", "")
    improved_pitch = get_improved_pitch(original_pitch, pitch_feedback)

    return improved_pitch.text

if __name__ == "__main__":
    testcase_name = "artisanloop" # Change the testcases here

    with open(f"testcases/{testcase_name}.txt", "r") as f:
        original_pitch = f.read()
    
    pitch_feedback = get_rag_feedback_with_search(original_pitch, "Social Impact") # Adjust the audience as needed
    # peek_retrieved_context(pitch_feedback)

    pitch_feedback = pitch_feedback["answer"]
    
    improved_pitch = get_improved_pitch(original_pitch, pitch_feedback)
    print(improved_pitch.text)
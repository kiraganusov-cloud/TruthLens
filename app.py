from dotenv import load_dotenv
import gradio as gr
from huggingface_hub import InferenceClient
import os
import requests
from sentence_transformers import SentenceTransformer
import torch

load_dotenv()
API_KEY = os.environ["GOOGLE_FACTCHECK_KEY"]

URL = "https://factchecktools.googleapis.com/v1alpha1/claims:search"


def search_factchecks(query):
    params = {
        "query": query,
        "key": API_KEY,
        "languageCode": "en",
        "pageSize": 5,
    }
    r = requests.get(URL, params=params, timeout=10)
    r.raise_for_status()
    return r.json()


model = SentenceTransformer('all-MiniLM-L6-v2')
client = InferenceClient("Qwen/Qwen2.5-7B-Instruct")

with open ("news_verification_knowledge_base.txt", "r", encoding="utf-8") as file:
    knowledge_base_txt = file.read()

divider = "--------------------------------------------------------"


def preprocess_text(text):

    content = text.strip()
    
    chunks = []
    for chunk in content.split(divider):
        stripped = chunk.strip()
        if stripped:
            chunks.append(stripped)


    return chunks

cleaned_chunks = preprocess_text(knowledge_base_txt)


def create_embeddings(cleaned_chunks):
    chunk_embeddings = model.encode(cleaned_chunks, convert_to_tensor=True)
    
    return chunk_embeddings

embeddings = create_embeddings(cleaned_chunks)


def get_top_chunks(query, chunk_embeddings, text_chunks):
    query_embedding = model.encode(query, convert_to_tensor=True)
    
    query_embedding_normalized = query_embedding / query_embedding.norm()
    chunk_embeddings_normalized = chunk_embeddings / chunk_embeddings.norm(dim=1, keepdim=True)

    similarities = torch.matmul(chunk_embeddings_normalized, query_embedding_normalized)

    top_indices = torch.topk(similarities, k=5).indices

    top_chunks = []
    for i in top_indices:
        chunk = text_chunks[i]
        top_chunks.append(chunk)

    return top_chunks

def respond(message, history):
    data = search_factchecks(message)
    claims = data.get("claims", [])

    if claims:
        messages = [{"role": "system", "content": f"You are a fact checker and you've checked some sources on the users query and this is the data you've found: {data}. You will share what you've found and link sources"}]

        if history:
            messages.extend(history)

        messages.append({"role": "user", "content": message})

        response = client.chat_completion(
            messages,
            max_tokens=300,
            temperature=0.3
        )

    else:
        info = get_top_chunks(message, embeddings, cleaned_chunks)
        
        messages = [{"role": "system", "content": f"You are a fact checker that bases your answers on the following texts {info}. You are succint and precise and provide your proffesional opinion."}]
        
        if history:
            messages.extend(history)
            
        messages.append({"role": "user", "content": message})
        
        response = client.chat_completion(
            messages,
            max_tokens=300,
            temperature=0.3
        )    
    return response.choices[0].message.content.strip()


# Sage page, cream chat card, pine ink — palette pulled from the TruthLens wireframe
PAGE_TOP, PAGE_BOTTOM = "#DCE9CB", "#BFD8A4"   # the green page
CREAM, CREAM_EDGE = "#FBF9F2", "#EFEADC"       # the chat card
PINE, FOREST, FOREST_DARK = "#16413A", "#2F6B4F", "#24523C"
INK, INK_SOFT = "#1B2B22", "#5C6F62"

sage = gr.themes.Color(
    c50="#F2F7EC", c100="#E3EFD9", c200="#C9DFB6", c300="#A7CB8D",
    c400="#7FB267", c500="#5C9A4C", c600="#45803B", c700="#366530",
    c800="#2C5028", c900="#244222", c950="#10240F", name="sage",
)

custom_theme = gr.themes.Soft(
    primary_hue=sage,           # custom ramp — "emerald" can't take our exact greens
    secondary_hue="teal",
    neutral_hue="stone",        # warm gray; slate went blue against cream
    spacing_size="md",
    radius_size="lg",
    text_size="md",
    font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    body_background_fill=f"linear-gradient(175deg, {PAGE_TOP} 0%, {PAGE_BOTTOM} 100%)",
    body_background_fill_dark=f"linear-gradient(175deg, {PAGE_TOP} 0%, {PAGE_BOTTOM} 100%)",
    body_text_color=INK, body_text_color_dark=INK, body_text_color_subdued=INK_SOFT,
    background_fill_primary=CREAM, background_fill_primary_dark=CREAM,
    background_fill_secondary=CREAM_EDGE, background_fill_secondary_dark=CREAM_EDGE,
    block_background_fill=CREAM, block_background_fill_dark=CREAM,
    panel_background_fill=CREAM, panel_background_fill_dark=CREAM,
    block_border_width="1px",
    block_border_color="#D5DFC6", block_border_color_dark="#D5DFC6",
    border_color_primary="#D5DFC6", border_color_primary_dark="#D5DFC6",
    border_color_accent=FOREST, color_accent_soft="#E6F0DA",
    block_radius="20px", block_shadow="0 14px 34px rgba(22, 65, 58, 0.13)",
    block_title_text_color=PINE, block_title_text_weight="600",
    block_label_background_fill=CREAM_EDGE, block_label_text_color=PINE,
    input_background_fill="#FFFFFF", input_background_fill_dark="#FFFFFF",
    input_border_color="#DCE3D0", input_border_color_dark="#DCE3D0",
    input_border_color_focus=FOREST, input_placeholder_color=INK_SOFT,
    input_radius="14px", input_shadow="0 1px 2px rgba(22, 65, 58, 0.06)",
    button_large_radius="14px", button_small_radius="12px",
    button_primary_background_fill=FOREST, button_primary_background_fill_dark=FOREST,
    button_primary_background_fill_hover=FOREST_DARK,
    button_primary_border_color=FOREST, button_primary_text_color="#FFFFFF",
    button_secondary_background_fill="#FFFFFF", button_secondary_background_fill_dark="#FFFFFF",
    button_secondary_background_fill_hover="#EFF4E8",
    button_secondary_border_color="#D5DFC6", button_secondary_text_color=FOREST_DARK,
    link_text_color=FOREST_DARK, link_text_color_hover=PINE, link_text_color_visited=FOREST_DARK,
)

# Make dark mode render identically to light mode: copy every light value
# onto its _dark counterpart, so nothing flips on a dark-set browser.
for name in list(vars(custom_theme)):
    if name.endswith("_dark"):
        continue
    value = getattr(custom_theme, name)
    if isinstance(value, str) and hasattr(custom_theme, name + "_dark"):
        setattr(custom_theme, name + "_dark", value)


custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Shantell+Sans:wght@600;700&display=swap');
/* Green page shows through. width:100% is load-bearing — without it the
   container is a flex item with no width and shrink-wraps to the message. */
.gradio-container {
    background: transparent !important;
    width: 100% !important;
    max-width: 1500px !important;
    margin: 0 auto !important;
    padding: 28px 16px 48px !important;
}
.gradio-container .prose h1, .gradio-container .prose h2 { color: #16413A; }
.gradio-container .prose h1 {
    font-family: 'Inter', 'Inter', sans-serif !important;
    font-weight: 700;
    font-size: 2.6rem;
    margin-bottom: 4px;
}
/* The cream card — fixed box, long answers scroll inside it instead of
   stretching it. Change 560px and nothing else moves. */
.gradio-container #chatbot {
    background: #FBF9F2 !important;
    border: 1px solid #D5DFC6 !important;
    border-radius: 22px !important;
    box-shadow: 0 16px 40px rgba(22, 65, 58, 0.16) !important;
    padding: 10px !important;
    width: 100% !important;
    height: 560px !important;
    min-height: 560px !important;
    max-height: 560px !important;
    flex-grow: 0 !important;
}
#chatbot .bubble-wrap { overflow-y: auto !important; }
/* One bubble, one outline. Style .message.bot only — the [data-testid] wrapper
   around it is a separate element, and bordering both drew the double edge. */
#chatbot .message.bot {
    background: #FFFFFF !important;
    border: 1px solid #E7E2D4 !important;
    color: #1B2B22 !important;
    border-radius: 16px 16px 16px 4px !important;
}
#chatbot .message.user {
    background: #E4EFD6 !important;
    border: 1px solid #CFDCBE !important;
    color: #1B2B22 !important;
    border-radius: 16px 16px 4px 16px !important;
}
/* Active state = the mint pill from the wireframe. */
.gradio-container button.selected {
    background: #7FE3B0 !important;
    color: #16413A !important;
    border-color: #16413A !important;
}
.gradio-container :focus-visible {
    outline: 2px solid #2F6B4F !important;
    outline-offset: 2px;
}
@media (prefers-reduced-motion: reduce) {
    .gradio-container * { animation: none !important; transition: none !important; }
}
@media (max-width: 640px) {
    .gradio-container { padding: 14px 10px 28px !important; }
    .gradio-container .prose h1 { font-size: 2rem; }
    .gradio-container #chatbot { height: 60vh !important; min-height: 60vh !important; max-height: 60vh !important; }
.gradio-container .tab-nav button {
    font-size: 5rem !important;
    padding: 14px 28px !important;
}
}
.gradio-container, .light .gradio-container, .dark .gradio-container { color-scheme: light !important; }

"""


with gr.Blocks() as demo:
    gr.Image("TruthLens.png")
    gr.Markdown("""
    # Welcome to TruthLens
    <b>TruthLens</b> helps users verify overstated or false news headlines found on social media. Simply input the news title you are you curious about into the chatbot!
    
    <br>
    """)
    with gr.Tab("Chat"):
        chatbot = gr.ChatInterface(
            fn=respond,
            examples=["How do I check whether a news article is credible?", "What are some telltale signs of a false headline?"],
            chatbot=gr.Chatbot(elem_id="chatbot"),
            autofocus=False
        )
    with gr.Tab("Trusted Sources"):
        gr.Markdown(""" 
        <h2 style="text-align: center;">Helpful Resources</h2>
        <h3 style="text-align: center;">Here are some digital newspapers that are reliable with real information, supported by sources. </h6>
        """)
        
        gr.Button(link="https://apnews.com/", link_target="_blank", value="Associated Press", elem_classes="resource-btn")
        gr.Button(link="https://www.nytimes.com/", link_target="_blank", value="The New York Times", elem_classes="resource-btn")
        gr.Button(link="https://www.theguardian.com/us", link_target="_blank", value="The Guardian", elem_classes="resource-btn")
        gr.Button(link="https://www.wsj.com/", link_target="_blank", value="The Wall Street Journal (WSJ)", elem_classes="resource-btn")
        gr.Button(link="https://www.washingtonpost.com/", link_target="_blank", value="The Washington Post", elem_classes="resource-btn")
        gr.Button(link="https://www.reuters.com/", link_target="_blank", value="Reuters", elem_classes="resource-btn")
        
demo.launch(theme=custom_theme, css=custom_css, ssr_mode=False, share=True)

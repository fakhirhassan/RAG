import tkinter as tk
from tkinter import filedialog, scrolledtext, messagebox
import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import ConversationalRetrievalChain
from langchain_openai import ChatOpenAI
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas

openai_key = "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"



vector_store = None
chat_history = []
pdf_filename = None 

# --- Load PDF and Embed ---
def load_pdf():
    global vector_store, chat_history, pdf_filename
    file_path = filedialog.askopenfilename(filetypes=[("PDF Files", "*.pdf")])
    if not file_path:
        return

    try:
        loader = PyPDFLoader(file_path)
        pages = loader.load()

        splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        docs = splitter.split_documents(pages)

        embeddings = OpenAIEmbeddings()
        vector_store = FAISS.from_documents(docs, embeddings)

        chat_history.clear()
        pdf_filename = os.path.basename(file_path)
        display_area.delete(1.0, tk.END)
        display_area.insert(tk.END, f"✅ PDF loaded: {pdf_filename}\n\nAsk a question below.\n")

    except Exception as e:
        messagebox.showerror("Error", f"Failed to load PDF: {e}")

# --- Handle user prompt ---
def handle_prompt():
    global vector_store, chat_history

    if vector_store is None:
        messagebox.showwarning("No PDF", "Please load a PDF file first.")
        return

    user_input = user_entry.get().strip()
    if not user_input:
        return

    user_entry.delete(0, tk.END)

    # Add user prompt to chat box
    display_area.insert(tk.END, f"\n🧑 You: {user_input}\n")
    display_area.see(tk.END)

    try:
        retriever = vector_store.as_retriever()
        qa_chain = ConversationalRetrievalChain.from_llm(
            llm=ChatOpenAI(model_name="gpt-4", temperature=0),
            retriever=retriever,
            return_source_documents=False
        )

        result = qa_chain({"question": user_input, "chat_history": chat_history})
        answer = result["answer"]
        chat_history.append((user_input, answer))

        display_area.insert(tk.END, f"🤖 Bot: {answer}\n")
        display_area.see(tk.END)

    except Exception as e:
        display_area.insert(tk.END, f"⚠️ Error: {e}\n")
        display_area.see(tk.END)

# --- Reset Chat ---
def reset_chat():
    chat_history.clear()
    display_area.delete(1.0, tk.END)
    display_area.insert(tk.END, "💬 Chat history cleared.\n")

# --- Export to PDF ---
def export_to_pdf():
    global chat_history, pdf_filename
    if not chat_history:
        messagebox.showinfo("No Chat", "No chat history to export.")
        return

    if not pdf_filename:
        messagebox.showinfo("No PDF", "Please load a PDF first.")
        return

    # Create output filename
    base = os.path.splitext(pdf_filename)[0]
    export_name = f"chat_on_{base}.pdf"

    try:
        c = canvas.Canvas(export_name, pagesize=letter)
        width, height = letter
        y = height - 40

        c.setFont("Helvetica-Bold", 14)
        c.drawString(40, y, f"Chat on PDF: {pdf_filename}")
        y -= 30

        c.setFont("Helvetica", 11)
        for q, a in chat_history:
            for line in [f"🧑 You: {q}", f"🤖 Bot: {a}", ""]:
                for subline in split_line(line, 90):
                    if y < 40:
                        c.showPage()
                        c.setFont("Helvetica", 11)
                        y = height - 40
                    c.drawString(40, y, subline)
                    y -= 15

        c.save()
        messagebox.showinfo("Exported", f"Chat exported to {export_name}")

    except Exception as e:
        messagebox.showerror("Export Error", str(e))

def split_line(text, max_length):
    """Split long lines for PDF rendering"""
    return [text[i:i+max_length] for i in range(0, len(text), max_length)]

# --- UI Setup ---
app = tk.Tk()
app.title("LangChain PDF Chat")
app.geometry("800x600")
app.configure(bg="#f0f0f0")

# Top Frame
top_frame = tk.Frame(app, bg="#f0f0f0")
top_frame.pack(pady=10)

load_btn = tk.Button(top_frame, text="📄 Load PDF", command=load_pdf)
load_btn.pack(side=tk.LEFT, padx=10)

reset_btn = tk.Button(top_frame, text="🗑️ Reset Chat", command=reset_chat)
reset_btn.pack(side=tk.LEFT, padx=10)

export_btn = tk.Button(top_frame, text="📝 Export as PDF", command=export_to_pdf)
export_btn.pack(side=tk.LEFT, padx=10)

# Chat Display
display_area = scrolledtext.ScrolledText(app, wrap=tk.WORD, height=25, font=("Segoe UI", 11))
display_area.pack(padx=20, pady=10, fill=tk.BOTH, expand=True)

# Bottom Frame
bottom_frame = tk.Frame(app, bg="#f0f0f0")
bottom_frame.pack(pady=5)

user_entry = tk.Entry(bottom_frame, font=("Segoe UI", 11), width=70)
user_entry.pack(side=tk.LEFT, padx=10)

send_btn = tk.Button(bottom_frame, text="➤ Send", command=handle_prompt)
send_btn.pack(side=tk.LEFT)

# Start App
display_area.insert(tk.END, "👋 Welcome to LangChain PDF Chat\nPlease load a PDF to begin.\n")
app.mainloop()
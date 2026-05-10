# main.py — run phases selectively

RUN_SCRAPER   = False   # set True only if you want to re-scrape
RUN_EMBEDDER  = False   # set True only if you want to re-embed
RUN_CHATBOT   = True    # this is what we run now

if RUN_SCRAPER:
    from scraper.scraper import scrape_all
    from scraper.sources import SOURCES
    scrape_all(SOURCES)

if RUN_EMBEDDER:
    from vector_embedder.embedder import build_vectorstore
    build_vectorstore()

if RUN_CHATBOT:
    from chatbot.rag import run_terminal_chat
    run_terminal_chat()
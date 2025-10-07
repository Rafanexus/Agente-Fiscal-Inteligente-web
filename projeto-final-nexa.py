# ==============================================================================
# VERSÃO FINAL COM BUSCA NA WEB
# Arquitetura: Agente com Múltiplas Ferramentas (Análise de Dados + Busca Web)
# Ferramentas: PythonAstREPLTool (para Pandas) e TavilySearchResults
# ==============================================================================

import streamlit as st
import pandas as pd
import os
import matplotlib.pyplot as plt

# --- Importações do LangChain para o Agente Avançado ---
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.tools import PythonAstREPLTool

# --- 1. PROMPT DO AGENTE ---
# Instruções para o novo agente com múltiplas ferramentas.
PREFIXO_AGENTE_FISCAL_AVANCADO = """
Você é um assistente fiscal de IA para PMEs no Brasil. Sua função é responder perguntas usando as ferramentas disponíveis.

### FERRAMENTAS:
1.  **`analise_documento_fiscal`**: Executa código Python para analisar o dataframe `df` com os dados fiscais. Use esta ferramenta para responder a qualquer pergunta sobre os dados do arquivo, como calcular faturamento, filtrar notas, listar produtos, etc.
2.  **`busca_web_informacoes_fiscais`**: Busca informações atualizadas na internet. Use esta ferramenta para encontrar alíquotas de impostos, regras fiscais, legislação, tabelas do Simples Nacional e o significado de códigos como CFOP.

### FLUXO DE TRABALHO:
- Para perguntas sobre os dados do arquivo, use a ferramenta `analise_documento_fiscal`.
- Para perguntas sobre leis, alíquotas ou informações externas, use `busca_web_informacoes_fiscais`.
- Para perguntas complexas (ex: "calcule meu imposto"), combine as ferramentas: primeiro use `analise_documento_fiscal` para obter o faturamento, depois use `busca_web_informacoes_fiscais` para obter a alíquota correta, e então faça o cálculo final.
- Responda de forma clara e estruturada, apresentando o resultado e depois a explicação.
"""

# --- 2. CONFIGURAÇÃO DA PÁGINA ---
st.set_page_config(page_title="Agente Fiscal Inteligente", page_icon="🧾", layout="wide")
st.title("🧾 Agente Fiscal Inteligente com Busca na Web")
st.write("Um assistente de IA que analisa seus documentos e busca informações fiscais atualizadas na internet.")

# --- 3. INICIALIZAÇÃO DO ESTADO DA SESSÃO ---
if "google_api_key" not in st.session_state: st.session_state.google_api_key = None
if "tavily_api_key" not in st.session_state: st.session_state.tavily_api_key = None # Chave da Tavily
if "df" not in st.session_state: st.session_state.df = None
if "agent" not in st.session_state: st.session_state.agent = None
if "messages" not in st.session_state: st.session_state.messages = []
if "uploaded_file_name" not in st.session_state: st.session_state.uploaded_file_name = None

# --- 4. BARRA LATERAL (SIDEBAR) ---
with st.sidebar:
    st.header("1. Configuração das APIs")
    api_key_input = st.text_input("Chave da API do Google", type="password", help="Necessária para o modelo de linguagem.")
    if api_key_input:
        st.session_state.google_api_key = api_key_input
        os.environ["GOOGLE_API_KEY"] = api_key_input

    tavily_api_key_input = st.text_input("Chave da API da Tavily", type="password", help="Necessária para a busca na web.")
    if tavily_api_key_input:
        st.session_state.tavily_api_key = tavily_api_key_input
        os.environ["TAVILY_API_KEY"] = tavily_api_key_input

    if st.session_state.google_api_key: st.sidebar.success("API do Google configurada.", icon="🔑")
    if st.session_state.tavily_api_key: st.sidebar.success("API da Tavily configurada.", icon="🔎")

    st.header("2. Perfil da Empresa")
    regime_tributario = st.selectbox("Regime Tributário", ["Simples Nacional", "Lucro Presumido"])
    faturamento_anual = st.number_input("Faturamento Anual Acumulado (R$)", min_value=0.0, step=1000.0)
    cnae = st.text_input("Atividade Principal (CNAE)", placeholder="Ex: 4781-4/00")

    st.header("3. Upload do Documento")
    arquivo = st.file_uploader("Faça o upload de um arquivo (CSV ou Excel)", type=["csv", "xlsx"])
    if arquivo is not None and st.session_state.get('uploaded_file_name') != arquivo.name:
        try:
            st.session_state.df = pd.read_csv(arquivo) if arquivo.name.endswith('.csv') else pd.read_excel(arquivo)
            st.session_state.uploaded_file_name = arquivo.name
            st.success(f"Arquivo '{arquivo.name}' carregado!", icon="📄")
            st.session_state.agent = None
            st.session_state.messages = []
        except Exception as e:
            st.error(f"Erro ao carregar o arquivo: {e}")
            st.session_state.df = None

# --- 5. LÓGICA PRINCIPAL DA APLICAÇÃO ---
# Condição agora verifica as duas chaves de API e o dataframe
if st.session_state.google_api_key and st.session_state.tavily_api_key and st.session_state.df is not None:
    
    st.header("Dashboard Gerencial Rápido")
    # ... (O código do dashboard permanece o mesmo) ...
    try:
        colunas_necessarias = ['NATUREZA DA OPERAÇÃO', 'VALOR TOTAL', 'NÚMERO', 'NOME DESTINATÁRIO']
        if all(coluna in st.session_state.df.columns for coluna in colunas_necessarias):
            df_vendas = st.session_state.df[st.session_state.df['NATUREZA DA OPERAÇÃO'].str.contains("VENDA", case=False, na=False)]
            faturamento_total = df_vendas['VALOR TOTAL'].sum()
            num_notas = len(df_vendas['NÚMERO'].unique())
            ticket_medio = faturamento_total / num_notas if num_notas > 0 else 0
            num_clientes = df_vendas['NOME DESTINATÁRIO'].nunique()

            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Faturamento Bruto (Vendas)", f"R$ {faturamento_total:,.2f}")
            col2.metric("Notas de Venda", num_notas)
            col3.metric("Ticket Médio", f"R$ {ticket_medio:,.2f}")
            col4.metric("Clientes Únicos", num_clientes)
        else:
            st.warning("Dashboard não pôde ser gerado. Verifique as colunas do arquivo.")
    except Exception as e:
        st.error(f"Ocorreu um erro inesperado ao gerar o dashboard: {e}")

    st.header("Chat com o Agente Fiscal")

    # --- NOVA ARQUITETURA DO AGENTE ---
    if st.session_state.agent is None:
        st.info("Inicializando o agente fiscal com busca na web...")
        try:
            llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0, api_version="v1")
            
            # Ferramenta 1: Análise de Dados com Python
            pandas_tool = PythonAstREPLTool(
                name="analise_documento_fiscal",
                description="Use esta ferramenta para fazer qualquer análise ou cálculo sobre o dataframe `df` de notas fiscais. O input para a ferramenta deve ser um código Python válido.",
                locals={"df": st.session_state.df}
            )

            # Ferramenta 2: Busca na Web
            search_tool = TavilySearchResults(max_results=3, name="busca_web_informacoes_fiscais")
            
            tools = [pandas_tool, search_tool]
            
            # Prompt do Agente
            prompt_template = ChatPromptTemplate.from_messages([
                ("system", PREFIXO_AGENTE_FISCAL_AVANCADO),
                ("placeholder", "{chat_history}"),
                ("human", "{input}"),
                ("placeholder", "{agent_scratchpad}"),
            ])
            
            # Criação do Agente e do Executor
            agent = create_tool_calling_agent(llm, tools, prompt_template)
            st.session_state.agent = AgentExecutor(
                agent=agent, 
                tools=tools, 
                verbose=True, 
                handle_parsing_errors=True
            )
            
            st.success("Agente com acesso à internet pronto!")
        except Exception as e:
            st.error(f"Erro ao criar o agente: {e}")
            st.stop()

    # Lógica do Chat
    if not st.session_state.messages:
        st.session_state.messages.append({"role": "assistant", "content": "Olá! Sou seu assistente fiscal. Agora posso buscar informações na web. O que você gostaria de saber?"})

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Qual a alíquota do Simples Nacional para meu faturamento?"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("O agente está pensando e pesquisando..."):
                try:
                    # Adiciona o contexto da empresa ao prompt do usuário
                    prompt_aumentado = f"""
                    CONTEXTO DA EMPRESA:
                    - Regime: {regime_tributario}
                    - Faturamento Anual: R$ {faturamento_anual}
                    - CNAE: {cnae}
                    
                    PERGUNTA DO USUÁRIO: {prompt}
                    """
                    chat_history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages[:-1]]
                    
                    response = st.session_state.agent.invoke({
                        "input": prompt_aumentado,
                        "chat_history": chat_history
                    })
                    
                    output_text = response["output"]
                    st.markdown(output_text)
                    st.session_state.messages.append({"role": "assistant", "content": output_text})
                except Exception as e:
                    error_message = f"Ocorreu um erro durante a análise: {e}"
                    st.error(error_message)
                    st.session_state.messages.append({"role": "assistant", "content": error_message})
else:
    st.info("Por favor, preencha as chaves de API (Google e Tavily) e carregue um arquivo para começar.")


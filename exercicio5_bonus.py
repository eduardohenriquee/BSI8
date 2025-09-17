"""
Exercício 5 — Bônus

Geração de texto: crie prompts diferentes para produzir respostas de atendimento consistentes 
e crie um pequeno guia de estilo (ex.: tom, comprimento, palavras proibidas).

MLOps: salve e carregue o melhor modelo e crie um script de inferência (função predict(text)).
"""

import pandas as pd
import numpy as np
import pickle
import json
from datetime import datetime
import os
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# PARTE 1: GERAÇÃO DE TEXTO - SISTEMA DE ATENDIMENTO
# =============================================================================

class SistemaAtendimento:
    """
    Sistema de geração de respostas de atendimento com guia de estilo
    """
    
    def __init__(self):
        self.guia_estilo = {
            "tom": "profissional, empático e solucionador",
            "comprimento": "respostas entre 50-150 palavras",
            "palavras_proibidas": [
                "problema", "erro", "falha", "defeito", "bug", 
                "não posso", "impossível", "nunca", "jamais"
            ],
            "palavras_recomendadas": [
                "oportunidade", "melhoria", "solução", "ajudar",
                "vamos resolver", "entendo", "compreendo", "vamos verificar"
            ],
            "estrutura": [
                "1. Reconhecimento da situação",
                "2. Empatia/entendimento", 
                "3. Solução proposta",
                "4. Próximos passos",
                "5. Disponibilidade para ajudar"
            ]
        }
        
        self.prompts = {
            "reclamação": """
            Você é um atendente especializado em resolver reclamações. 
            Responda de forma empática e proponha soluções concretas.
            Tom: profissional e solucionador.
            Evite palavras negativas, foque em soluções.
            """,
            
            "dúvida_técnica": """
            Você é um especialista técnico em atendimento.
            Explique de forma clara e didática, sem jargões técnicos.
            Tom: didático e paciente.
            Use exemplos práticos quando possível.
            """,
            
            "solicitação_geral": """
            Você é um atendente proativo e prestativo.
            Antecipe necessidades e ofereça ajuda adicional.
            Tom: prestativo e proativo.
            Seja específico nas orientações.
            """,
            
            "urgência": """
            Você é um atendente especializado em casos urgentes.
            Priorize rapidez e eficiência na resposta.
            Tom: direto e eficiente.
            Foque na solução imediata.
            """
        }
        
        # Inicializa modelo de geração (GPT-2 em português se disponível)
        self.gerador = None
        self._inicializar_gerador()
    
    def _inicializar_gerador(self):
        """Inicializa o modelo de geração de texto"""
        try:
            # Tenta carregar modelo em português
            self.gerador = pipeline(
                "text-generation",
                model="pierreguillou/gpt2-small-portuguese",
                device=-1  # CPU
            )
            print("Modelo de geração carregado: GPT-2 Português")
        except:
            try:
                # Fallback para modelo em inglês
                self.gerador = pipeline(
                    "text-generation",
                    model="gpt2",
                    device=-1
                )
                print("Modelo de geração carregado: GPT-2 Inglês")
            except Exception as e:
                print(f"Erro ao carregar modelo de geração: {e}")
                self.gerador = None
    
    def classificar_tipo_atendimento(self, texto):
        """Classifica o tipo de atendimento baseado no texto"""
        texto_lower = texto.lower()
        
        if any(palavra in texto_lower for palavra in ["reclamação", "reclamar", "problema", "insatisfeito"]):
            return "reclamação"
        elif any(palavra in texto_lower for palavra in ["como", "dúvida", "não sei", "ajuda"]):
            return "dúvida_técnica"
        elif any(palavra in texto_lower for palavra in ["urgente", "urgência", "emergência", "rápido"]):
            return "urgência"
        else:
            return "solicitação_geral"
    
    def gerar_resposta(self, texto_cliente, tipo_atendimento=None):
        """Gera resposta de atendimento baseada no texto do cliente"""
        if self.gerador is None:
            return self._gerar_resposta_template(texto_cliente, tipo_atendimento)
        
        # Classifica tipo se não fornecido
        if tipo_atendimento is None:
            tipo_atendimento = self.classificar_tipo_atendimento(texto_cliente)
        
        # Monta prompt
        prompt = f"{self.prompts[tipo_atendimento]}\n\nCliente: {texto_cliente}\nAtendente:"
        
        try:
            # Gera resposta
            resposta_gerada = self.gerador(
                prompt,
                max_length=len(prompt.split()) + 50,
                num_return_sequences=1,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.gerador.tokenizer.eos_token_id
            )
            
            # Extrai apenas a resposta do atendente
            resposta_completa = resposta_gerada[0]['generated_text']
            resposta = resposta_completa.split("Atendente:")[-1].strip()
            
            # Aplica filtros do guia de estilo
            resposta = self._aplicar_filtros_estilo(resposta)
            
            return resposta
            
        except Exception as e:
            print(f"Erro na geração: {e}")
            return self._gerar_resposta_template(texto_cliente, tipo_atendimento)
    
    def _gerar_resposta_template(self, texto_cliente, tipo_atendimento):
        """Gera resposta usando templates quando o modelo não está disponível"""
        templates = {
            "reclamação": """
            Entendo sua preocupação e lamento pela situação. 
            Vamos resolver isso juntos. Vou verificar imediatamente e 
            retornar com uma solução. Sua satisfação é nossa prioridade.
            """,
            "dúvida_técnica": """
            Ótima pergunta! Vou explicar passo a passo para você.
            Primeiro, vamos verificar sua configuração atual e depois
            te guiar através do processo. Estou aqui para ajudar!
            """,
            "solicitação_geral": """
            Obrigado por entrar em contato conosco. 
            Vou analisar sua solicitação e te retornar com as 
            informações necessárias. Como posso ajudar melhor?
            """,
            "urgência": """
            Entendo a urgência da situação. Vou priorizar seu caso
            e resolver isso o mais rápido possível. 
            Retorno em breve com uma solução.
            """
        }
        
        return templates.get(tipo_atendimento, templates["solicitação_geral"]).strip()
    
    def _aplicar_filtros_estilo(self, texto):
        """Aplica filtros do guia de estilo"""
        # Remove palavras proibidas
        for palavra in self.guia_estilo["palavras_proibidas"]:
            texto = texto.replace(palavra, "situação")
        
        # Limita comprimento
        palavras = texto.split()
        if len(palavras) > 150:
            texto = " ".join(palavras[:150]) + "..."
        elif len(palavras) < 50:
            texto += " Estou à disposição para qualquer dúvida adicional."
        
        return texto
    
    def exibir_guia_estilo(self):
        """Exibe o guia de estilo"""
        print("="*60)
        print("GUIA DE ESTILO - SISTEMA DE ATENDIMENTO")
        print("="*60)
        
        for categoria, conteudo in self.guia_estilo.items():
            print(f"\n{categoria.upper()}:")
            if isinstance(conteudo, list):
                for item in conteudo:
                    print(f"  • {item}")
            else:
                print(f"  {conteudo}")

# =============================================================================
# PARTE 2: MLOPS - SISTEMA DE MODELOS
# =============================================================================

class MLOpsManager:
    """
    Gerenciador MLOps para salvar, carregar e inferir modelos
    """
    
    def __init__(self, models_dir="models"):
        self.models_dir = models_dir
        self.modelos_salvos = {}
        self._criar_diretorio()
    
    def _criar_diretorio(self):
        """Cria diretório para modelos se não existir"""
        if not os.path.exists(self.models_dir):
            os.makedirs(self.models_dir)
            print(f"Diretório criado: {self.models_dir}")
    
    def salvar_modelo(self, modelo, nome_modelo, tipo="sklearn"):
        """
        Salva modelo no disco
        
        Args:
            modelo: Modelo treinado
            nome_modelo (str): Nome para identificar o modelo
            tipo (str): Tipo do modelo ('sklearn', 'transformers', 'custom')
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        nome_arquivo = f"{nome_modelo}_{timestamp}"
        
        try:
            if tipo == "sklearn":
                # Salva modelo sklearn
                caminho_modelo = os.path.join(self.models_dir, f"{nome_arquivo}.pkl")
                with open(caminho_modelo, 'wb') as f:
                    pickle.dump(modelo, f)
                
                # Salva metadados
                metadados = {
                    "nome": nome_modelo,
                    "tipo": tipo,
                    "timestamp": timestamp,
                    "caminho_modelo": caminho_modelo,
                    "status": "salvo"
                }
                
            elif tipo == "transformers":
                # Salva modelo transformers
                caminho_modelo = os.path.join(self.models_dir, nome_arquivo)
                modelo.save_pretrained(caminho_modelo)
                
                metadados = {
                    "nome": nome_modelo,
                    "tipo": tipo,
                    "timestamp": timestamp,
                    "caminho_modelo": caminho_modelo,
                    "status": "salvo"
                }
            
            # Salva metadados
            caminho_metadados = os.path.join(self.models_dir, f"{nome_arquivo}_metadata.json")
            with open(caminho_metadados, 'w') as f:
                json.dump(metadados, f, indent=2)
            
            self.modelos_salvos[nome_modelo] = metadados
            print(f"Modelo '{nome_modelo}' salvo com sucesso!")
            return caminho_modelo
            
        except Exception as e:
            print(f"Erro ao salvar modelo '{nome_modelo}': {e}")
            return None
    
    def carregar_modelo(self, nome_modelo):
        """
        Carrega modelo do disco
        
        Args:
            nome_modelo (str): Nome do modelo a ser carregado
            
        Returns:
            Modelo carregado ou None se erro
        """
        try:
            if nome_modelo not in self.modelos_salvos:
                print(f"Modelo '{nome_modelo}' não encontrado nos metadados")
                return None
            
            metadados = self.modelos_salvos[nome_modelo]
            caminho_modelo = metadados["caminho_modelo"]
            tipo = metadados["tipo"]
            
            if tipo == "sklearn":
                with open(caminho_modelo, 'rb') as f:
                    modelo = pickle.load(f)
            elif tipo == "transformers":
                # Carrega modelo transformers
                modelo = AutoModelForSequenceClassification.from_pretrained(caminho_modelo)
            else:
                print(f"Tipo de modelo '{tipo}' não suportado")
                return None
            
            print(f"Modelo '{nome_modelo}' carregado com sucesso!")
            return modelo
            
        except Exception as e:
            print(f"Erro ao carregar modelo '{nome_modelo}': {e}")
            return None
    
    def listar_modelos(self):
        """Lista todos os modelos salvos"""
        print("="*50)
        print("MODELOS SALVOS")
        print("="*50)
        
        if not self.modelos_salvos:
            print("Nenhum modelo salvo encontrado.")
            return
        
        for nome, metadados in self.modelos_salvos.items():
            print(f"\nNome: {nome}")
            print(f"Tipo: {metadados['tipo']}")
            print(f"Timestamp: {metadados['timestamp']}")
            print(f"Status: {metadados['status']}")

class SistemaInferencia:
    """
    Sistema de inferência unificado para diferentes tipos de modelos
    """
    
    def __init__(self, mlops_manager):
        self.mlops_manager = mlops_manager
        self.modelos_carregados = {}
    
    def carregar_modelo_inferencia(self, nome_modelo):
        """Carrega modelo para inferência"""
        modelo = self.mlops_manager.carregar_modelo(nome_modelo)
        if modelo is not None:
            self.modelos_carregados[nome_modelo] = modelo
            return True
        return False
    
    def predict(self, texto, nome_modelo, tipo_modelo="sklearn"):
        """
        Função unificada de predição
        
        Args:
            texto (str): Texto para classificar
            nome_modelo (str): Nome do modelo a usar
            tipo_modelo (str): Tipo do modelo
            
        Returns:
            dict: Resultado da predição
        """
        try:
            if nome_modelo not in self.modelos_carregados:
                if not self.carregar_modelo_inferencia(nome_modelo):
                    return {"erro": "Modelo não encontrado"}
            
            modelo = self.modelos_carregados[nome_modelo]
            
            if tipo_modelo == "sklearn":
                # Modelo sklearn (TF-IDF + LR)
                if hasattr(modelo, 'predict'):
                    predicao = modelo.predict([texto])[0]
                    if hasattr(modelo, 'predict_proba'):
                        probabilidades = modelo.predict_proba([texto])[0]
                        return {
                            "predicao": predicao,
                            "probabilidades": probabilidades.tolist(),
                            "confianca": float(max(probabilidades))
                        }
                    else:
                        return {"predicao": predicao}
                else:
                    return {"erro": "Modelo sklearn inválido"}
            
            elif tipo_modelo == "transformers":
                # Modelo transformers
                return {"erro": "Inferência transformers não implementada neste exemplo"}
            
            else:
                return {"erro": f"Tipo de modelo '{tipo_modelo}' não suportado"}
                
        except Exception as e:
            return {"erro": f"Erro na predição: {str(e)}"}

# =============================================================================
# FUNÇÕES PRINCIPAIS
# =============================================================================

def demonstrar_geracao_texto():
    """Demonstra o sistema de geração de texto"""
    print("=== DEMONSTRAÇÃO: GERAÇÃO DE TEXTO ===\n")
    
    sistema = SistemaAtendimento()
    sistema.exibir_guia_estilo()
    
    # Exemplos de textos de clientes
    exemplos = [
        "Estou muito insatisfeito com o produto que comprei. Não funciona como esperado!",
        "Como faço para alterar minha senha? Não consigo acessar minha conta.",
        "Preciso de ajuda urgente! Meu pedido não chegou e preciso para hoje.",
        "Gostaria de saber mais sobre as funcionalidades do sistema."
    ]
    
    print("\n" + "="*60)
    print("EXEMPLOS DE GERAÇÃO DE RESPOSTAS")
    print("="*60)
    
    for i, texto_cliente in enumerate(exemplos, 1):
        print(f"\n--- Exemplo {i} ---")
        print(f"Cliente: {texto_cliente}")
        
        tipo = sistema.classificar_tipo_atendimento(texto_cliente)
        resposta = sistema.gerar_resposta(texto_cliente, tipo)
        
        print(f"Tipo: {tipo}")
        print(f"Atendente: {resposta}")

def demonstrar_mlops():
    """Demonstra o sistema MLOps"""
    print("\n=== DEMONSTRAÇÃO: MLOPS ===\n")
    
    # Cria gerenciador MLOps
    mlops = MLOpsManager()
    
    # Simula um modelo sklearn simples
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    
    # Dados de exemplo
    textos = ["produto excelente", "produto ruim", "produto bom", "produto péssimo"]
    labels = ["positivo", "negativo", "positivo", "negativo"]
    
    # Treina modelo simples
    vectorizer = TfidfVectorizer()
    X = vectorizer.fit_transform(textos)
    modelo = LogisticRegression()
    modelo.fit(X, labels)
    
    # Cria modelo wrapper
    class ModeloWrapper:
        def __init__(self, vectorizer, model):
            self.vectorizer = vectorizer
            self.model = model
        
        def predict(self, textos):
            X = self.vectorizer.transform(textos)
            return self.model.predict(X)
        
        def predict_proba(self, textos):
            X = self.vectorizer.transform(textos)
            return self.model.predict_proba(X)
    
    modelo_wrapper = ModeloWrapper(vectorizer, modelo)
    
    # Salva modelo
    mlops.salvar_modelo(modelo_wrapper, "modelo_sentimento", "sklearn")
    
    # Lista modelos
    mlops.listar_modelos()
    
    # Sistema de inferência
    sistema_inf = SistemaInferencia(mlops)
    
    # Testa predição
    print("\n=== TESTE DE INFERÊNCIA ===")
    textos_teste = ["produto fantástico", "produto terrível"]
    
    for texto in textos_teste:
        resultado = sistema_inf.predict(texto, "modelo_sentimento", "sklearn")
        print(f"Texto: {texto}")
        print(f"Predição: {resultado}")
        print()

def main():
    """Função principal"""
    print("=== Exercício 5: Bônus - Geração de Texto e MLOps ===\n")
    
    # Demonstra geração de texto
    demonstrar_geracao_texto()
    
    # Demonstra MLOps
    demonstrar_mlops()
    
    print("\n" + "="*60)
    print("CONCLUSÃO")
    print("="*60)
    print("✅ Sistema de geração de texto implementado com guia de estilo")
    print("✅ Sistema MLOps para salvar/carregar modelos")
    print("✅ Função predict() unificada para inferência")
    print("✅ Estrutura escalável para diferentes tipos de modelos")

if __name__ == "__main__":
    main()

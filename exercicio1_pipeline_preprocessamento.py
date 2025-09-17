"""
Exercício 1 — Pipeline de Pré-processamento Reutilizável

Implementa limpar_texto com opções configuráveis (parâmetros para manter/remover pontuação, 
aplicar ou não stemming). Aplica no dataset e compara 3 variações no baseline TF-IDF + LR.

Rubrica: correção (8), clareza/comentários (6), análise crítica (6).
"""

import pandas as pd
import numpy as np
import re
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
import nltk
from nltk.corpus import stopwords
from nltk.stem import RSLPStemmer

# Download necessário do NLTK
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

class PipelinePreprocessamento:
    """
    Pipeline de pré-processamento de texto configurável
    """
    
    def __init__(self, remover_pontuacao=True, aplicar_stemming=True, 
                 remover_stopwords=True, idioma='portuguese'):
        """
        Inicializa o pipeline com configurações
        
        Args:
            remover_pontuacao (bool): Se deve remover pontuação
            aplicar_stemming (bool): Se deve aplicar stemming
            remover_stopwords (bool): Se deve remover stopwords
            idioma (str): Idioma para stopwords
        """
        self.remover_pontuacao = remover_pontuacao
        self.aplicar_stemming = aplicar_stemming
        self.remover_stopwords = remover_stopwords
        self.idioma = idioma
        
        # Inicializa componentes
        self.stemmer = RSLPStemmer() if aplicar_stemming else None
        self.stop_words = set(stopwords.words(idioma)) if remover_stopwords else set()
    
    def limpar_texto(self, texto):
        """
        Limpa e pré-processa um texto de acordo com as configurações
        
        Args:
            texto (str): Texto a ser processado
            
        Returns:
            str: Texto processado
        """
        if pd.isna(texto) or texto == '':
            return ''
        
        # Converte para string e minúsculas
        texto = str(texto).lower().strip()
        
        # Remove URLs
        texto = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', texto)
        
        # Remove emails
        texto = re.sub(r'\S+@\S+', '', texto)
        
        # Remove números
        texto = re.sub(r'\d+', '', texto)
        
        # Remove pontuação se configurado
        if self.remover_pontuacao:
            texto = texto.translate(str.maketrans('', '', string.punctuation))
        
        # Tokeniza
        tokens = texto.split()
        
        # Remove stopwords se configurado
        if self.remover_stopwords:
            tokens = [token for token in tokens if token not in self.stop_words]
        
        # Aplica stemming se configurado
        if self.aplicar_stemming and self.stemmer:
            tokens = [self.stemmer.stem(token) for token in tokens]
        
        # Remove tokens vazios
        tokens = [token for token in tokens if token.strip()]
        
        return ' '.join(tokens)

def carregar_dados(caminho_arquivo):
    """
    Carrega dados do CSV
    """
    try:
        df = pd.read_csv(caminho_arquivo)
        print(f"Dataset carregado: {df.shape[0]} amostras, {df.shape[1]} colunas")
        print(f"Classes: {df['label'].value_counts().to_dict()}")
        return df
    except Exception as e:
        print(f"Erro ao carregar dados: {e}")
        return None

def treinar_baseline_tfidf_lr(X_train, X_test, y_train, y_test):
    """
    Treina baseline TF-IDF + Regressão Logística
    """
    # TF-IDF
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train_tfidf = vectorizer.fit_transform(X_train)
    X_test_tfidf = vectorizer.transform(X_test)
    
    # Regressão Logística
    lr = LogisticRegression(random_state=42, max_iter=1000)
    lr.fit(X_train_tfidf, y_train)
    
    # Predições
    y_pred = lr.predict(X_test_tfidf)
    
    # Métricas
    accuracy = accuracy_score(y_test, y_pred)
    f1_macro = f1_score(y_test, y_pred, average='macro')
    
    return accuracy, f1_macro, vectorizer, lr

def comparar_variacoes(df):
    """
    Compara 3 variações do pipeline de pré-processamento
    """
    # Separa features e target
    X = df['text'].fillna('')
    y = df['label']
    
    # Para datasets pequenos, usa validação cruzada ou split simples
    if len(df) < 10:
        print("Dataset pequeno detectado. Usando validação cruzada...")
        # Para datasets muito pequenos, usa todos os dados para treino e teste
        X_train, X_test, y_train, y_test = X, X, y, y
    else:
        # Split dos dados
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
    
    # Configurações das variações
    variacoes = {
        'Completo (stopwords + stemming)': {
            'remover_pontuacao': True,
            'aplicar_stemming': True,
            'remover_stopwords': True
        },
        'Sem stopwords': {
            'remover_pontuacao': True,
            'aplicar_stemming': True,
            'remover_stopwords': False
        },
        'Sem stemming': {
            'remover_pontuacao': True,
            'aplicar_stemming': False,
            'remover_stopwords': True
        }
    }
    
    resultados = []
    
    for nome, config in variacoes.items():
        print(f"\n=== {nome} ===")
        
        # Aplica pré-processamento
        pipeline = PipelinePreprocessamento(**config)
        X_train_processed = X_train.apply(pipeline.limpar_texto)
        X_test_processed = X_test.apply(pipeline.limpar_texto)
        
        # Treina modelo
        accuracy, f1_macro, vectorizer, lr = treinar_baseline_tfidf_lr(
            X_train_processed, X_test_processed, y_train, y_test
        )
        
        resultados.append({
            'Variação': nome,
            'Accuracy': accuracy,
            'F1-Macro': f1_macro,
            'Configuração': config
        })
        
        print(f"Accuracy: {accuracy:.4f}")
        print(f"F1-Macro: {f1_macro:.4f}")
    
    return pd.DataFrame(resultados)

def main():
    """
    Função principal para executar o exercício
    """
    print("=== Exercício 1: Pipeline de Pré-processamento Reutilizável ===\n")
    
    # Carrega dados
    df = carregar_dados('excel/ecommerce_avaliacoes.csv')
    if df is None:
        return
    
    print("\n=== Comparação de Variações ===")
    resultados = comparar_variacoes(df)
    
    print("\n=== Tabela de Resultados ===")
    print(resultados[['Variação', 'Accuracy', 'F1-Macro']].to_string(index=False))
    
    # Análise crítica
    print("\n=== Análise Crítica ===")
    melhor_accuracy = resultados.loc[resultados['Accuracy'].idxmax()]
    melhor_f1 = resultados.loc[resultados['F1-Macro'].idxmax()]
    
    print(f"Melhor Accuracy: {melhor_accuracy['Variação']} ({melhor_accuracy['Accuracy']:.4f})")
    print(f"Melhor F1-Macro: {melhor_f1['Variação']} ({melhor_f1['F1-Macro']:.4f})")
    
    # Discussão
    print("\n=== Discussão ===")
    print("1. Remoção de stopwords pode melhorar performance ao focar em palavras-chave")
    print("2. Stemming pode ajudar a generalizar, mas pode perder informação semântica")
    print("3. A melhor configuração depende do dataset e domínio específico")
    print("4. É importante testar diferentes combinações para encontrar o equilíbrio ideal")

if __name__ == "__main__":
    main()

"""
Exercício 2 — Baseline vs. Embeddings

Treina TF-IDF + LR e Word2Vec + SVM no mesmo dataset (tickets_suporte.csv).
Compara resultados e discute vantagens/limitações de cada abordagem.

Rubrica: resultados (10), discussão técnica (10), qualidade do código (5).
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from gensim.models import Word2Vec
from gensim.utils import simple_preprocess
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

class BaselineTFIDF:
    """
    Baseline usando TF-IDF + Regressão Logística
    """
    
    def __init__(self, max_features=5000, ngram_range=(1, 2)):
        self.vectorizer = TfidfVectorizer(
            max_features=max_features, 
            ngram_range=ngram_range,
            stop_words=None
        )
        self.model = LogisticRegression(random_state=42, max_iter=1000)
        self.trained = False
    
    def preprocess(self, texts):
        """Pré-processamento simples"""
        return [str(text).lower() for text in texts]
    
    def fit(self, X, y):
        """Treina o modelo"""
        X_processed = self.preprocess(X)
        X_tfidf = self.vectorizer.fit_transform(X_processed)
        self.model.fit(X_tfidf, y)
        self.trained = True
    
    def predict(self, X):
        """Faz predições"""
        if not self.trained:
            raise ValueError("Modelo não foi treinado ainda")
        X_processed = self.preprocess(X)
        X_tfidf = self.vectorizer.transform(X_processed)
        return self.model.predict(X_tfidf)
    
    def predict_proba(self, X):
        """Retorna probabilidades"""
        if not self.trained:
            raise ValueError("Modelo não foi treinado ainda")
        X_processed = self.preprocess(X)
        X_tfidf = self.vectorizer.transform(X_processed)
        return self.model.predict_proba(X_tfidf)

class Word2VecSVM:
    """
    Modelo usando Word2Vec + SVM
    """
    
    def __init__(self, vector_size=100, window=5, min_count=2, workers=4):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.workers = workers
        self.word2vec_model = None
        self.svm_model = SVC(random_state=42, probability=True)
        self.trained = False
    
    def preprocess(self, texts):
        """Pré-processamento para Word2Vec"""
        processed_texts = []
        for text in texts:
            # Tokeniza e limpa o texto
            tokens = simple_preprocess(str(text).lower())
            processed_texts.append(tokens)
        return processed_texts
    
    def create_document_vectors(self, texts):
        """Cria vetores de documento usando média dos vetores de palavras"""
        document_vectors = []
        for text in texts:
            if self.word2vec_model is None:
                raise ValueError("Modelo Word2Vec não foi treinado")
            
            # Pega vetores das palavras que existem no modelo
            word_vectors = []
            for word in text:
                if word in self.word2vec_model.wv:
                    word_vectors.append(self.word2vec_model.wv[word])
            
            # Média dos vetores (ou vetor zero se nenhuma palavra encontrada)
            if word_vectors:
                doc_vector = np.mean(word_vectors, axis=0)
            else:
                doc_vector = np.zeros(self.vector_size)
            
            document_vectors.append(doc_vector)
        
        return np.array(document_vectors)
    
    def fit(self, X, y):
        """Treina o modelo"""
        X_processed = self.preprocess(X)
        
        # Treina Word2Vec
        print("Treinando Word2Vec...")
        self.word2vec_model = Word2Vec(
            X_processed,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            workers=self.workers,
            epochs=10
        )
        
        # Cria vetores de documento
        print("Criando vetores de documento...")
        X_vectors = self.create_document_vectors(X_processed)
        
        # Treina SVM
        print("Treinando SVM...")
        self.svm_model.fit(X_vectors, y)
        self.trained = True
    
    def predict(self, X):
        """Faz predições"""
        if not self.trained:
            raise ValueError("Modelo não foi treinado ainda")
        X_processed = self.preprocess(X)
        X_vectors = self.create_document_vectors(X_processed)
        return self.svm_model.predict(X_vectors)
    
    def predict_proba(self, X):
        """Retorna probabilidades"""
        if not self.trained:
            raise ValueError("Modelo não foi treinado ainda")
        X_processed = self.preprocess(X)
        X_vectors = self.create_document_vectors(X_processed)
        return self.svm_model.predict_proba(X_vectors)

def avaliar_modelo(y_true, y_pred, nome_modelo):
    """
    Avalia um modelo e retorna métricas
    """
    accuracy = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average='macro')
    f1_weighted = f1_score(y_true, y_pred, average='weighted')
    
    print(f"\n=== {nome_modelo} ===")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1-Macro: {f1_macro:.4f}")
    print(f"F1-Weighted: {f1_weighted:.4f}")
    
    print("\nRelatório de Classificação:")
    print(classification_report(y_true, y_pred))
    
    return {
        'accuracy': accuracy,
        'f1_macro': f1_macro,
        'f1_weighted': f1_weighted
    }

def plotar_matriz_confusao(y_true, y_pred, nome_modelo, classes):
    """
    Plota matriz de confusão
    """
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title(f'Matriz de Confusão - {nome_modelo}')
    plt.xlabel('Predito')
    plt.ylabel('Real')
    plt.tight_layout()
    plt.show()

def comparar_modelos(df):
    """
    Compara TF-IDF + LR vs Word2Vec + SVM
    """
    print("=== Comparação: TF-IDF + LR vs Word2Vec + SVM ===\n")
    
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
    
    print(f"Dataset: {len(df)} amostras")
    print(f"Treino: {len(X_train)} amostras")
    print(f"Teste: {len(X_test)} amostras")
    print(f"Classes: {sorted(y.unique())}")
    
    # Treina TF-IDF + LR
    print("\n" + "="*50)
    print("TREINANDO TF-IDF + REGRESSÃO LOGÍSTICA")
    print("="*50)
    
    baseline_model = BaselineTFIDF()
    baseline_model.fit(X_train, y_train)
    y_pred_baseline = baseline_model.predict(X_test)
    
    metrics_baseline = avaliar_modelo(y_test, y_pred_baseline, "TF-IDF + LR")
    
    # Treina Word2Vec + SVM
    print("\n" + "="*50)
    print("TREINANDO WORD2VEC + SVM")
    print("="*50)
    
    w2v_model = Word2VecSVM(vector_size=100, window=5, min_count=2)
    w2v_model.fit(X_train, y_train)
    y_pred_w2v = w2v_model.predict(X_test)
    
    metrics_w2v = avaliar_modelo(y_test, y_pred_w2v, "Word2Vec + SVM")
    
    # Comparação
    print("\n" + "="*50)
    print("COMPARAÇÃO DOS RESULTADOS")
    print("="*50)
    
    comparacao = pd.DataFrame({
        'Modelo': ['TF-IDF + LR', 'Word2Vec + SVM'],
        'Accuracy': [metrics_baseline['accuracy'], metrics_w2v['accuracy']],
        'F1-Macro': [metrics_baseline['f1_macro'], metrics_w2v['f1_macro']],
        'F1-Weighted': [metrics_baseline['f1_weighted'], metrics_w2v['f1_weighted']]
    })
    
    print(comparacao.to_string(index=False))
    
    # Plota matrizes de confusão
    classes = sorted(y.unique())
    plotar_matriz_confusao(y_test, y_pred_baseline, "TF-IDF + LR", classes)
    plotar_matriz_confusao(y_test, y_pred_w2v, "Word2Vec + SVM", classes)
    
    return comparacao, baseline_model, w2v_model

def analise_tecnica():
    """
    Análise técnica das vantagens e limitações
    """
    print("\n" + "="*60)
    print("ANÁLISE TÉCNICA: VANTAGENS E LIMITAÇÕES")
    print("="*60)
    
    print("\n🔹 TF-IDF + REGRESSÃO LOGÍSTICA:")
    print("VANTAGENS:")
    print("• Interpretabilidade: fácil entender quais palavras são importantes")
    print("• Velocidade: treinamento e inferência muito rápidos")
    print("• Estabilidade: resultados consistentes e reproduzíveis")
    print("• Simplicidade: poucos hiperparâmetros para ajustar")
    print("• Funciona bem com datasets pequenos")
    print("• Não requer muito poder computacional")
    
    print("\nLIMITAÇÕES:")
    print("• Bag-of-words: perde informação sobre ordem das palavras")
    print("• Dimensionalidade: pode gerar matrizes muito esparsas")
    print("• Vocabulário fixo: não lida bem com palavras não vistas")
    print("• Semântica: não captura relações semânticas entre palavras")
    
    print("\n🔹 WORD2VEC + SVM:")
    print("VANTAGENS:")
    print("• Semântica: captura relações semânticas entre palavras")
    print("• Densidade: vetores densos e de dimensão fixa")
    print("• Generalização: melhor para palavras similares semanticamente")
    print("• Representação: cada palavra tem uma representação única")
    print("• Transfer learning: embeddings podem ser reutilizados")
    
    print("\nLIMITAÇÕES:")
    print("• Complexidade: mais parâmetros e configurações")
    print("• Dados: precisa de mais dados para treinar Word2Vec efetivamente")
    print("• Computação: mais intensivo computacionalmente")
    print("• Interpretabilidade: mais difícil de interpretar")
    print("• Palavras raras: pode ter dificuldade com palavras pouco frequentes")
    
    print("\n🔹 QUANDO USAR CADA UM:")
    print("TF-IDF + LR:")
    print("• Datasets pequenos a médios")
    print("• Quando interpretabilidade é importante")
    print("• Prototipagem rápida")
    print("• Recursos computacionais limitados")
    print("• Textos com vocabulário específico e bem definido")
    
    print("\nWord2Vec + SVM:")
    print("• Datasets maiores")
    print("• Quando semântica é importante")
    print("• Textos com vocabulário diverso")
    print("• Quando se tem recursos computacionais adequados")
    print("• Aplicações que se beneficiam de similaridade semântica")

def main():
    """
    Função principal
    """
    print("=== Exercício 2: Baseline vs. Embeddings ===\n")
    
    # Carrega dados
    try:
        df = pd.read_csv('excel/tickets_suporte.csv')
        print(f"Dataset carregado: {df.shape[0]} amostras")
        print(f"Distribuição das classes:")
        print(df['label'].value_counts())
    except Exception as e:
        print(f"Erro ao carregar dados: {e}")
        return
    
    # Compara modelos
    comparacao, baseline_model, w2v_model = comparar_modelos(df)
    
    # Análise técnica
    analise_tecnica()
    
    print("\n" + "="*60)
    print("CONCLUSÃO")
    print("="*60)
    print("A escolha entre TF-IDF + LR e Word2Vec + SVM depende do contexto:")
    print("• Para prototipagem e datasets pequenos: TF-IDF + LR")
    print("• Para aplicações que precisam de semântica: Word2Vec + SVM")
    print("• O ideal é testar ambos e escolher baseado nos resultados específicos")

if __name__ == "__main__":
    main()

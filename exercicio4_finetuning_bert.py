"""
Exercício 4 — Fine-tuning Leve com BERT em Português Brasileiro

Faz fine-tuning em subset pequeno (≤ 1.000 linhas) do CSV de sentimento.
Compara com o baseline TF-IDF + LR.
Mostra matriz de confusão e F1-macro.

Rubrica: execução correta (10), comparação e análise (10), boas práticas (5).
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer, EarlyStoppingCallback
)
from datasets import Dataset
import warnings
warnings.filterwarnings('ignore')

class BaselineTFIDF:
    """Baseline TF-IDF + Regressão Logística"""
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        self.model = LogisticRegression(random_state=42, max_iter=1000)
        self.trained = False
    
    def fit(self, X, y):
        X_tfidf = self.vectorizer.fit_transform(X)
        self.model.fit(X_tfidf, y)
        self.trained = True
    
    def predict(self, X):
        if not self.trained:
            raise ValueError("Modelo não treinado")
        X_tfidf = self.vectorizer.transform(X)
        return self.model.predict(X_tfidf)
    
    def predict_proba(self, X):
        if not self.trained:
            raise ValueError("Modelo não treinado")
        X_tfidf = self.vectorizer.transform(X)
        return self.model.predict_proba(X_tfidf)

class BERTFineTuner:
    """Fine-tuning de BERT para classificação de sentimento"""
    
    def __init__(self, model_name="neuralmind/bert-base-portuguese-cased"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        self.label2id = None
        self.id2label = None
        self.trained = False
    
    def prepare_data(self, texts, labels):
        """Prepara dados para o BERT"""
        # Mapeia labels
        unique_labels = sorted(set(labels))
        self.label2id = {label: idx for idx, label in enumerate(unique_labels)}
        self.id2label = {idx: label for label, idx in self.label2id.items()}
        
        # Converte labels para IDs
        label_ids = [self.label2id[label] for label in labels]
        
        # Tokeniza textos
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        
        # Tokeniza todos os textos
        tokenized = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt"
        )
        
        # Adiciona labels
        tokenized['labels'] = torch.tensor(label_ids)
        
        return tokenized
    
    def create_dataset(self, texts, labels):
        """Cria dataset para treinamento"""
        tokenized = self.prepare_data(texts, labels)
        
        # Converte para formato do HuggingFace
        dataset_dict = {
            'input_ids': tokenized['input_ids'],
            'attention_mask': tokenized['attention_mask'],
            'labels': tokenized['labels']
        }
        
        return Dataset.from_dict(dataset_dict)
    
    def compute_metrics(self, eval_pred):
        """Computa métricas para avaliação"""
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=1)
        
        accuracy = accuracy_score(labels, predictions)
        f1 = f1_score(labels, predictions, average='macro')
        
        return {
            'accuracy': accuracy,
            'f1_macro': f1
        }
    
    def train(self, train_texts, train_labels, val_texts, val_labels, 
              num_epochs=3, batch_size=8, learning_rate=2e-5):
        """Treina o modelo BERT"""
        print("Preparando dados para treinamento...")
        
        # Cria datasets
        train_dataset = self.create_dataset(train_texts, train_labels)
        val_dataset = self.create_dataset(val_texts, val_labels)
        
        # Inicializa modelo
        if self.model is None:
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name,
                num_labels=len(self.label2id),
                id2label=self.id2label,
                label2id=self.label2id
            )
        
        # Configurações de treinamento
        training_args = TrainingArguments(
            output_dir='./bert_results',
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            warmup_steps=100,
            weight_decay=0.01,
            logging_dir='./logs',
            logging_steps=10,
            evaluation_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1_macro",
            greater_is_better=True,
            save_total_limit=2,
            report_to=None  # Desabilita wandb
        )
        
        # Cria trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            compute_metrics=self.compute_metrics,
            callbacks=[EarlyStoppingCallback(early_stopping_patience=2)]
        )
        
        print("Iniciando treinamento...")
        trainer.train()
        
        self.trained = True
        return trainer
    
    def predict(self, texts):
        """Faz predições"""
        if not self.trained:
            raise ValueError("Modelo não treinado")
        
        # Tokeniza textos
        tokenized = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt"
        )
        
        # Predições
        with torch.no_grad():
            outputs = self.model(**tokenized)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
            predicted_ids = torch.argmax(predictions, dim=-1)
        
        # Converte IDs para labels
        predicted_labels = [self.id2label[id.item()] for id in predicted_ids]
        probabilities = predictions.numpy()
        
        return predicted_labels, probabilities

def plotar_matriz_confusao(y_true, y_pred, classes, titulo):
    """Plota matriz de confusão"""
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=classes, yticklabels=classes)
    plt.title(titulo)
    plt.xlabel('Predito')
    plt.ylabel('Real')
    plt.tight_layout()
    plt.show()

def comparar_modelos(df, max_samples=1000):
    """Compara BERT fine-tuned vs TF-IDF + LR"""
    print("=== Comparação: BERT Fine-tuned vs TF-IDF + LR ===\n")
    
    # Limita dataset se necessário
    if len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42)
        print(f"Dataset limitado a {max_samples} amostras")
    
    # Separa features e target
    X = df['text'].fillna('').tolist()
    y = df['label'].tolist()
    
    # Split dos dados
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Split adicional para validação do BERT
    X_train_bert, X_val, y_train_bert, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    
    print(f"Treino BERT: {len(X_train_bert)} amostras")
    print(f"Validação BERT: {len(X_val)} amostras")
    print(f"Teste: {len(X_test)} amostras")
    print(f"Classes: {sorted(set(y))}")
    
    # Treina baseline TF-IDF + LR
    print("\n" + "="*50)
    print("TREINANDO BASELINE TF-IDF + LR")
    print("="*50)
    
    baseline = BaselineTFIDF()
    baseline.fit(X_train, y_train)
    y_pred_baseline = baseline.predict(X_test)
    
    # Métricas baseline
    accuracy_baseline = accuracy_score(y_test, y_pred_baseline)
    f1_baseline = f1_score(y_test, y_pred_baseline, average='macro')
    
    print(f"Baseline - Accuracy: {accuracy_baseline:.4f}")
    print(f"Baseline - F1-Macro: {f1_baseline:.4f}")
    
    # Treina BERT
    print("\n" + "="*50)
    print("TREINANDO BERT FINE-TUNED")
    print("="*50)
    
    bert_tuner = BERTFineTuner()
    trainer = bert_tuner.train(
        X_train_bert, y_train_bert, 
        X_val, y_val,
        num_epochs=3,
        batch_size=4,  # Batch menor para evitar OOM
        learning_rate=2e-5
    )
    
    # Predições BERT
    y_pred_bert, _ = bert_tuner.predict(X_test)
    
    # Métricas BERT
    accuracy_bert = accuracy_score(y_test, y_pred_bert)
    f1_bert = f1_score(y_test, y_pred_bert, average='macro')
    
    print(f"BERT - Accuracy: {accuracy_bert:.4f}")
    print(f"BERT - F1-Macro: {f1_bert:.4f}")
    
    # Comparação
    print("\n" + "="*50)
    print("COMPARAÇÃO DOS RESULTADOS")
    print("="*50)
    
    comparacao = pd.DataFrame({
        'Modelo': ['TF-IDF + LR', 'BERT Fine-tuned'],
        'Accuracy': [accuracy_baseline, accuracy_bert],
        'F1-Macro': [f1_baseline, f1_bert]
    })
    
    print(comparacao.to_string(index=False))
    
    # Relatórios detalhados
    print("\n=== Relatório TF-IDF + LR ===")
    print(classification_report(y_test, y_pred_baseline))
    
    print("\n=== Relatório BERT Fine-tuned ===")
    print(classification_report(y_test, y_pred_bert))
    
    # Matrizes de confusão
    classes = sorted(set(y))
    plotar_matriz_confusao(y_test, y_pred_baseline, classes, "TF-IDF + LR")
    plotar_matriz_confusao(y_test, y_pred_bert, classes, "BERT Fine-tuned")
    
    return comparacao, baseline, bert_tuner

def analise_resultados(comparacao):
    """Analisa os resultados da comparação"""
    print("\n" + "="*60)
    print("ANÁLISE DOS RESULTADOS")
    print("="*60)
    
    tfidf_acc = comparacao.iloc[0]['Accuracy']
    bert_acc = comparacao.iloc[1]['Accuracy']
    tfidf_f1 = comparacao.iloc[0]['F1-Macro']
    bert_f1 = comparacao.iloc[1]['F1-Macro']
    
    print(f"\n📊 MÉTRICAS:")
    print(f"• TF-IDF + LR: Accuracy={tfidf_acc:.4f}, F1-Macro={tfidf_f1:.4f}")
    print(f"• BERT Fine-tuned: Accuracy={bert_acc:.4f}, F1-Macro={bert_f1:.4f}")
    
    print(f"\n🔍 ANÁLISE:")
    if bert_acc > tfidf_acc:
        print("✅ BERT superou o baseline em accuracy")
    else:
        print("⚠️  Baseline superou BERT em accuracy")
    
    if bert_f1 > tfidf_f1:
        print("✅ BERT superou o baseline em F1-macro")
    else:
        print("⚠️  Baseline superou BERT em F1-macro")
    
    print(f"\n💡 OBSERVAÇÕES:")
    print("• Fine-tuning de BERT pode ser sensível ao tamanho do dataset")
    print("• BERT geralmente performa melhor com mais dados")
    print("• Baseline TF-IDF + LR é mais simples e pode ser suficiente")
    print("• BERT captura melhor nuances semânticas do texto")

def main():
    """Função principal"""
    print("=== Exercício 4: Fine-tuning Leve com BERT ===\n")
    
    # Carrega dados
    try:
        df = pd.read_csv('excel/ecommerce_avaliacoes.csv')
        print(f"Dataset carregado: {df.shape[0]} amostras")
        print(f"Distribuição das classes:")
        print(df['label'].value_counts())
    except Exception as e:
        print(f"Erro ao carregar dados: {e}")
        return
    
    # Verifica se há GPU disponível
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Dispositivo: {device}")
    
    # Compara modelos
    comparacao, baseline, bert_tuner = comparar_modelos(df, max_samples=1000)
    
    # Análise dos resultados
    analise_resultados(comparacao)
    
    print("\n" + "="*60)
    print("CONCLUSÃO")
    print("="*60)
    print("O fine-tuning de BERT foi implementado com sucesso.")
    print("A comparação mostra as diferenças entre abordagens tradicionais e transformers.")
    print("O BERT pode ser vantajoso para textos complexos, mas o baseline pode ser suficiente para casos simples.")

if __name__ == "__main__":
    main()

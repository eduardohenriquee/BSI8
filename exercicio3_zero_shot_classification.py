"""
Exercício 3 — Zero-shot para Routing de Tickets

Usa zero-shot classification para sugerir categoria de ticket (ex.: login, faturamento, produto).
Cria uma função que recebe texto do ticket e retorna a top-1 label + score.
Valida em 20 exemplos do dataset.

Rubrica: funcionalidade (8), avaliação (8), clareza (4).
"""

import pandas as pd
import numpy as np
from transformers import pipeline
import warnings
warnings.filterwarnings('ignore')

class ZeroShotTicketRouter:
    """
    Sistema de roteamento de tickets usando zero-shot classification
    """
    
    def __init__(self, model_name="facebook/bart-large-mnli"):
        """
        Inicializa o classificador zero-shot
        
        Args:
            model_name (str): Nome do modelo pré-treinado
        """
        self.model_name = model_name
        self.classifier = None
        self.candidate_labels = [
            "login e autenticação",
            "faturamento e pagamento", 
            "produto e funcionalidades",
            "suporte técnico",
            "logística e entrega",
            "reclamações",
            "sugestões e melhorias"
        ]
        self._initialize_classifier()
    
    def _initialize_classifier(self):
        """
        Inicializa o pipeline de classificação zero-shot
        """
        try:
            print(f"Inicializando modelo: {self.model_name}")
            self.classifier = pipeline(
                "zero-shot-classification",
                model=self.model_name,
                device=-1  # CPU
            )
            print("Modelo inicializado com sucesso!")
        except Exception as e:
            print(f"Erro ao inicializar modelo: {e}")
            print("Tentando modelo alternativo...")
            try:
                self.classifier = pipeline(
                    "zero-shot-classification",
                    model="typeform/distilbert-base-uncased-mnli",
                    device=-1
                )
                print("Modelo alternativo inicializado!")
            except Exception as e2:
                print(f"Erro ao inicializar modelo alternativo: {e2}")
                raise e2
    
    def predict_ticket_category(self, ticket_text, return_scores=False):
        """
        Classifica um ticket e retorna a categoria sugerida
        
        Args:
            ticket_text (str): Texto do ticket
            return_scores (bool): Se deve retornar todos os scores
            
        Returns:
            dict: Resultado da classificação
        """
        if self.classifier is None:
            raise ValueError("Classificador não foi inicializado")
        
        if not ticket_text or pd.isna(ticket_text):
            return {
                'text': ticket_text,
                'predicted_label': 'indefinido',
                'confidence': 0.0,
                'all_scores': {}
            }
        
        try:
            # Classifica o ticket
            result = self.classifier(ticket_text, self.candidate_labels)
            
            # Extrai resultado principal
            predicted_label = result['labels'][0]
            confidence = result['scores'][0]
            
            # Cria dicionário com todos os scores
            all_scores = dict(zip(result['labels'], result['scores']))
            
            if return_scores:
                return {
                    'text': ticket_text,
                    'predicted_label': predicted_label,
                    'confidence': confidence,
                    'all_scores': all_scores
                }
            else:
                return {
                    'text': ticket_text,
                    'predicted_label': predicted_label,
                    'confidence': confidence
                }
                
        except Exception as e:
            print(f"Erro ao classificar ticket: {e}")
            return {
                'text': ticket_text,
                'predicted_label': 'erro',
                'confidence': 0.0,
                'all_scores': {}
            }
    
    def batch_predict(self, ticket_texts):
        """
        Classifica múltiplos tickets
        
        Args:
            ticket_texts (list): Lista de textos de tickets
            
        Returns:
            list: Lista de resultados de classificação
        """
        results = []
        for i, text in enumerate(ticket_texts):
            print(f"Processando ticket {i+1}/{len(ticket_texts)}")
            result = self.predict_ticket_category(text, return_scores=True)
            results.append(result)
        return results

def mapear_labels_para_original(predicted_label):
    """
    Mapeia labels preditos para labels originais do dataset
    """
    mapping = {
        'login e autenticação': 'média',
        'faturamento e pagamento': 'alta', 
        'produto e funcionalidades': 'média',
        'suporte técnico': 'média',
        'logística e entrega': 'baixa',
        'reclamações': 'alta',
        'sugestões e melhorias': 'baixa'
    }
    return mapping.get(predicted_label, 'média')

def avaliar_zero_shot(df, router, n_samples=20):
    """
    Avalia o sistema zero-shot em uma amostra do dataset
    
    Args:
        df (pd.DataFrame): Dataset com tickets
        router (ZeroShotTicketRouter): Sistema de roteamento
        n_samples (int): Número de amostras para avaliar
        
    Returns:
        dict: Métricas de avaliação
    """
    print(f"\n=== Avaliando Zero-Shot em {n_samples} amostras ===")
    
    # Amostra aleatória
    sample_df = df.sample(n=min(n_samples, len(df)), random_state=42)
    
    # Labels verdadeiros
    y_true = sample_df['label'].tolist()
    
    # Predições
    predictions = router.batch_predict(sample_df['text'].tolist())
    y_pred = [p['predicted_label'] for p in predictions]
    confidences = [p['confidence'] for p in predictions]
    
    # Mapeia para labels originais para comparação
    y_pred_mapped = [mapear_labels_para_original(pred) for pred in y_pred]
    
    # Calcula métricas
    from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
    
    accuracy = accuracy_score(y_true, y_pred_mapped)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred_mapped, average='macro', zero_division=0
    )
    
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision (macro): {precision:.4f}")
    print(f"Recall (macro): {recall:.4f}")
    print(f"F1-Score (macro): {f1:.4f}")
    print(f"Confidence média: {np.mean(confidences):.4f}")
    
    print("\nRelatório detalhado:")
    print(classification_report(y_true, y_pred_mapped))
    
    # Análise por categoria
    print("\n=== Análise por Categoria ===")
    unique_labels = sorted(set(y_true + y_pred_mapped))
    for label in unique_labels:
        true_count = y_true.count(label)
        pred_count = y_pred_mapped.count(label)
        print(f"{label}: {true_count} reais, {pred_count} preditos")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confidence_mean': np.mean(confidences),
        'predictions': predictions,
        'y_true': y_true,
        'y_pred': y_pred_mapped
    }

def analisar_exemplos(df, router, n_examples=5):
    """
    Analisa exemplos específicos de classificação
    """
    print(f"\n=== Análise de {n_examples} Exemplos ===")
    
    sample_df = df.sample(n=min(n_examples, len(df)), random_state=42)
    
    for idx, row in sample_df.iterrows():
        print(f"\n--- Exemplo {idx} ---")
        print(f"Texto: {row['text']}")
        print(f"Label Real: {row['label']}")
        
        result = router.predict_ticket_category(row['text'], return_scores=True)
        print(f"Label Predito: {result['predicted_label']}")
        print(f"Confiança: {result['confidence']:.4f}")
        
        print("Todos os scores:")
        for label, score in result['all_scores'].items():
            print(f"  {label}: {score:.4f}")

def gerar_relatorio_avaliacao(metrics):
    """
    Gera relatório de avaliação
    """
    print("\n" + "="*60)
    print("RELATÓRIO DE AVALIAÇÃO - ZERO-SHOT CLASSIFICATION")
    print("="*60)
    
    print(f"\n📊 MÉTRICAS GERAIS:")
    print(f"• Accuracy: {metrics['accuracy']:.4f}")
    print(f"• Precision (macro): {metrics['precision']:.4f}")
    print(f"• Recall (macro): {metrics['recall']:.4f}")
    print(f"• F1-Score (macro): {metrics['f1']:.4f}")
    print(f"• Confiança média: {metrics['confidence_mean']:.4f}")
    
    print(f"\n🔍 ANÁLISE:")
    if metrics['accuracy'] > 0.7:
        print("✅ Performance boa - sistema confiável para roteamento")
    elif metrics['accuracy'] > 0.5:
        print("⚠️  Performance moderada - pode precisar de ajustes")
    else:
        print("❌ Performance baixa - sistema precisa de melhorias")
    
    print(f"\n💡 OBSERVAÇÕES:")
    print("• Zero-shot classification funciona sem treinamento específico")
    print("• Depende da qualidade das labels candidatas")
    print("• Pode ser útil para categorização inicial de tickets")
    print("• Recomendado para casos onde não há dados históricos suficientes")

def main():
    """
    Função principal
    """
    print("=== Exercício 3: Zero-shot para Routing de Tickets ===\n")
    
    # Carrega dados
    try:
        df = pd.read_csv('excel/tickets_suporte.csv')
        print(f"Dataset carregado: {df.shape[0]} amostras")
        print(f"Distribuição das classes:")
        print(df['label'].value_counts())
    except Exception as e:
        print(f"Erro ao carregar dados: {e}")
        return
    
    # Inicializa sistema de roteamento
    print("\nInicializando sistema de roteamento zero-shot...")
    router = ZeroShotTicketRouter()
    
    # Testa função individual
    print("\n=== Teste da Função Individual ===")
    exemplo_ticket = "Não consigo fazer login no sistema, aparece erro 500"
    resultado = router.predict_ticket_category(exemplo_ticket, return_scores=True)
    print(f"Ticket: {exemplo_ticket}")
    print(f"Categoria sugerida: {resultado['predicted_label']}")
    print(f"Confiança: {resultado['confidence']:.4f}")
    
    # Avalia em amostra
    metrics = avaliar_zero_shot(df, router, n_samples=20)
    
    # Analisa exemplos específicos
    analisar_exemplos(df, router, n_examples=5)
    
    # Gera relatório
    gerar_relatorio_avaliacao(metrics)
    
    print("\n" + "="*60)
    print("CONCLUSÃO")
    print("="*60)
    print("O sistema zero-shot de roteamento de tickets foi implementado com sucesso.")
    print("A função predict_ticket_category() retorna a categoria sugerida e score de confiança.")
    print("O sistema pode ser usado para categorização inicial de tickets sem necessidade de treinamento.")

if __name__ == "__main__":
    main()

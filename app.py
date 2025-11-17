import gradio as gr
import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Créer le dossier plots s'il n'existe pas
os.makedirs('plots', exist_ok=True)

# Charger le modèle, le scaler et les noms des features
with open('model.pkl', 'rb') as f:
    model = pickle.load(f)

with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)

with open('feature_names.pkl', 'rb') as f:
    feature_names = pickle.load(f)

# Fonction pour créer le graphique d'importance des features
def plot_feature_importance():
    plt.figure(figsize=(10, 6))
    importance = model.feature_importances_
    indices = np.argsort(importance)[::-1]
    
    plt.bar(range(len(importance)), importance[indices])
    plt.xticks(range(len(importance)), 
               [feature_names[i] for i in indices], 
               rotation=45, ha='right')
    plt.title('Importance des Features', fontsize=14, fontweight='bold')
    plt.xlabel('Features')
    plt.ylabel('Importance')
    plt.tight_layout()
    
    filepath = 'plots/feature_importance.png'
    plt.savefig(filepath, dpi=100, bbox_inches='tight')
    plt.close()
    return filepath

# Fonction pour créer le résumé des inputs
def plot_input_summary(inputs):
    plt.figure(figsize=(10, 6))
    
    colors = sns.color_palette("husl", len(feature_names))
    plt.barh(feature_names, inputs, color=colors)
    plt.title('Résumé des Caractéristiques de la Maison', 
              fontsize=14, fontweight='bold')
    plt.xlabel('Valeur')
    plt.tight_layout()
    
    filepath = 'plots/input_summary.png'
    plt.savefig(filepath, dpi=100, bbox_inches='tight')
    plt.close()
    return filepath

# Fonction pour créer le graphique de prédiction avec intervalle de confiance
def plot_prediction_confidence(prediction, lower_bound, upper_bound):
    plt.figure(figsize=(10, 6))
    
    categories = ['Limite Basse', 'Prédiction', 'Limite Haute']
    values = [lower_bound, prediction, upper_bound]
    colors = ['#ff6b6b', '#4ecdc4', '#95e1d3']
    
    bars = plt.bar(categories, values, color=colors, alpha=0.7, edgecolor='black')
    
    # Ajouter les valeurs au-dessus des barres
    for bar, value in zip(bars, values):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'${value:,.0f}',
                ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.title('Prédiction avec Intervalle de Confiance (95%)', 
              fontsize=14, fontweight='bold')
    plt.ylabel('Prix ($)')
    plt.tight_layout()
    
    filepath = 'plots/prediction_confidence.png'
    plt.savefig(filepath, dpi=100, bbox_inches='tight')
    plt.close()
    return filepath

# Fonction de prédiction principale
def predict_price(square_feet, bedrooms, bathrooms, age_years, 
                  lot_size, garage_spaces, neighborhood_score):
    
    # Préparer les inputs
    inputs = np.array([[square_feet, bedrooms, bathrooms, age_years, 
                        lot_size, garage_spaces, neighborhood_score]])
    
    # Normaliser
    inputs_scaled = scaler.transform(inputs)
    
    # Prédiction
    prediction = model.predict(inputs_scaled)[0]
    
    # Calculer l'intervalle de confiance (95%)
    # Utiliser les prédictions de tous les arbres
    tree_predictions = np.array([tree.predict(inputs_scaled)[0] 
                                  for tree in model.estimators_])
    std = np.std(tree_predictions)
    confidence_interval = 1.96 * std  # 95% de confiance
    
    lower_bound = prediction - confidence_interval
    upper_bound = prediction + confidence_interval
    
    # Créer les visualisations
    importance_plot = plot_feature_importance()
    summary_plot = plot_input_summary(inputs[0])
    confidence_plot = plot_prediction_confidence(prediction, lower_bound, upper_bound)
    
    # Texte de résultat
    result_text = f"""
    ## Prédiction du Prix de la Maison
    
    **Prix Prédit:** ${prediction:,.2f}
    
    **Intervalle de Confiance (95%):**
    - Limite Basse: ${lower_bound:,.2f}
    - Limite Haute: ${upper_bound:,.2f}
    
    Le prix réel de cette maison a 95% de chances de se situer dans cet intervalle.
    """
    
    return result_text, importance_plot, summary_plot, confidence_plot

# Créer l'interface Gradio
with gr.Blocks(title="Prédicteur de Prix Immobiliers", theme=gr.themes.Soft()) as demo:
    
    gr.Markdown("# 🏡 Prédicteur de Prix Immobiliers")
    gr.Markdown("Utilisez ce modèle de Machine Learning pour estimer le prix d'une maison.")
    
    with gr.Row():
        with gr.Column():
            square_feet = gr.Slider(800, 4000, value=2000, step=50, 
                                    label="Surface (pieds carrés)")
            bedrooms = gr.Slider(1, 6, value=3, step=1, 
                                label="Nombre de chambres")
            bathrooms = gr.Slider(1, 4, value=2, step=1, 
                                 label="Nombre de salles de bain")
            age_years = gr.Slider(0, 50, value=10, step=1, 
                                 label="Âge de la maison (années)")
        
        with gr.Column():
            lot_size = gr.Slider(2000, 10000, value=5000, step=100, 
                                label="Taille du terrain (pieds carrés)")
            garage_spaces = gr.Slider(0, 3, value=2, step=1, 
                                     label="Places de garage")
            neighborhood_score = gr.Slider(1, 10, value=7, step=1, 
                                          label="Score du quartier")
    
    predict_button = gr.Button("🔮 Prédire le Prix", variant="primary")
    
    output_text = gr.Markdown()
    
    with gr.Row():
        plot1 = gr.Image(label="Importance des Features")
        plot2 = gr.Image(label="Résumé des Inputs")
    
    plot3 = gr.Image(label="Prédiction avec Intervalle de Confiance")
    
    # Connecter le bouton à la fonction
    predict_button.click(
        fn=predict_price,
        inputs=[square_feet, bedrooms, bathrooms, age_years, 
                lot_size, garage_spaces, neighborhood_score],
        outputs=[output_text, plot1, plot2, plot3]
    )
    
    gr.Markdown("---")
    gr.Markdown("💡 **Astuce:** Ajustez les paramètres et cliquez sur 'Prédire le Prix' pour voir l'estimation.")

# Lancer l'application
if __name__ == "__main__":
    demo.launch()
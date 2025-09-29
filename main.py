from flask import Flask, render_template, request, redirect, url_for, flash
import pandas as pd
import numpy as np
import os
import re
import logging
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import plotly.express as px
import plotly.io as pio
import requests
from io import StringIO

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__)
app.secret_key = os.environ.get('SECRET_KEY', 'dev-secret-key-2023')

# Hugging Face dataset URLs
INITIAL_DF_URL = "https://huggingface.co/datasets/Gavinug/initial_df/resolve/main/initial_df.csv"
FINAL_DF_URL = "https://huggingface.co/datasets/Gavinug/final_df/resolve/main/final_df.csv"

# Global variables for data
df = pd.DataFrame()
idf = pd.DataFrame()
final_df = pd.DataFrame()
vectorizer = None
tfidf_matrix = None


def load_data():
    """Load datasets from Hugging Face URLs, with sample data fallback"""
    global df, idf, final_df, vectorizer, tfidf_matrix

    try:
        logger.info("Attempting to load datasets from Hugging Face URLs...")

        # Download and load initial_df.csv
        response_initial = requests.get(INITIAL_DF_URL)
        response_initial.raise_for_status()  # Raise exception for bad status
        df = pd.read_csv(StringIO(response_initial.text), dtype={'id': str})
        logger.info(f"Initial data loaded. Shape: {df.shape}")

        # Download and load final_df.csv
        response_final = requests.get(FINAL_DF_URL)
        response_final.raise_for_status()
        final_df = pd.read_csv(StringIO(response_final.text), dtype={'id': str})
        logger.info(f"Final data loaded. Shape: {final_df.shape}")

    except Exception as e:
        logger.error(f"Failed to load from Hugging Face: {str(e)}")
        logger.info("Creating sample datasets for demonstration...")

        # Create sample data
        df = pd.DataFrame({
            'id': ['1705.10311', '1312.6114', '1409.1556'],
            'title': ['Attention Is All You Need', 'Auto-Encoding Variational Bayes',
                      'Very Deep Convolutional Networks'],
            'authors': ['Author 1 et al.', 'Author 2 et al.', 'Author 3 et al.'],
            'categories': ['cs.CL cs.LG', 'stat.ML cs.LG', 'cs.CV'],
            'abstract': ['Abstract 1', 'Abstract 2', 'Abstract 3']
        })
        final_df = pd.DataFrame({
            'id': ['1705.10311', '1312.6114', '1409.1556'],
            'final_text': ['transformer attention deep learning', 'variational autoencoder bayesian',
                           'convolutional neural networks']
        })

    # Create idf
    idf = df.reset_index()

    # Ensure required columns exist and clean data
    for data in [df, final_df]:
        if 'id' in data.columns:
            data['id'] = data['id'].astype(str)
        if 'title' in data.columns and 'abstract' in data.columns:
            data.dropna(subset=['title', 'abstract'], inplace=True)

    # Create final_text for TF-IDF if not present
    if 'final_text' not in final_df.columns and 'title' in df.columns:
        final_df['final_text'] = df['title'] + ' ' + df['abstract'] + ' ' + df['categories']

    # Initialize TF-IDF Vectorizer
    try:
        vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
        tfidf_matrix = vectorizer.fit_transform(final_df['final_text'])
        logger.info(f"TF-IDF matrix created. Shape: {tfidf_matrix.shape}")
    except Exception as e:
        logger.error(f"Error creating TF-IDF matrix: {str(e)}")
        vectorizer = None
        tfidf_matrix = None

    return True


# Load data when app starts
load_data()


def search_dataframe(search_df, keywords, num_results=None):
    """Search dataframe for keywords across title, abstract, and categories"""
    try:
        if search_df.empty:
            logger.warning("Search dataframe is empty")
            return pd.DataFrame()

        if isinstance(keywords, str):
            keywords = [keywords]

        pattern = "|".join([re.escape(keyword) for keyword in keywords])
        mask = (
                search_df['title'].str.contains(pattern, case=False, na=False) |
                search_df['abstract'].str.contains(pattern, case=False, na=False) |
                search_df['categories'].str.contains(pattern, case=False, na=False)
        )
        result_df = search_df[mask]

        if num_results is not None:
            result_df = result_df.head(num_results)

        logger.info(f"Search returned {len(result_df)} results")
        return result_df
    except Exception as e:
        logger.error(f"Error in search_dataframe: {str(e)}")
        return pd.DataFrame()


def get_recommendations(paper_id, n_recommendations=10):
    """Get paper recommendations based on TF-IDF similarity"""
    try:
        if final_df.empty or tfidf_matrix is None or vectorizer is None:
            logger.warning("No data or TF-IDF matrix for recommendations")
            return pd.DataFrame()

        paper_idx = final_df[final_df['id'] == paper_id].index
        if len(paper_idx) == 0:
            logger.warning(f"Paper ID {paper_id} not found")
            return pd.DataFrame()

        paper_idx = paper_idx[0]
        cosine_sim = cosine_similarity(tfidf_matrix[paper_idx], tfidf_matrix).flatten()
        related_indices = cosine_sim.argsort()[-(n_recommendations + 1):][::-1]
        related_indices = [i for i in related_indices if i != paper_idx][:n_recommendations]

        recommendations = final_df.iloc[related_indices][['id', 'title', 'authors', 'categories', 'abstract']].copy()
        recommendations['similarity_score'] = [f"{cosine_sim[i] * 100:.1f}%" for i in related_indices]

        logger.info(f"Generated {len(recommendations)} recommendations for paper {paper_id}")
        return recommendations
    except Exception as e:
        logger.error(f"Error in get_recommendations: {str(e)}")
        return pd.DataFrame()


# Routes
@app.route('/')
def home():
    return render_template('home.html')


@app.route('/search-by-name', methods=['GET', 'POST'])
def searchname():
    if request.method == 'POST':
        rname = request.form.get('rname', '').strip()
        npapers = int(request.form.get('npapers', 10))

        if not rname:
            flash('Please enter a search term', 'warning')
            return redirect(url_for('searchname'))

        logger.info(f"Search by name: '{rname}', num_results: {npapers}")
        return redirect(url_for('results', rname=rname, n=npapers))

    return render_template('searchbyname.html')


@app.route('/search-by-id', methods=['GET', 'POST'])
def search_byid():
    if request.method == 'POST':
        rid = request.form.get('rid', '').strip()

        if not rid:
            flash('Please enter a paper ID', 'warning')
            return redirect(url_for('search_byid'))

        logger.info(f"Search by ID: {rid}")
        return redirect(url_for('paper_info', rid=rid))

    return render_template('search_papers.html')


@app.route('/recommend', methods=['GET', 'POST'])
def recommend():
    if request.method == 'POST':
        rid = request.form.get('rid', '').strip()
        npapers = int(request.form.get('npapers', 10))

        if not rid:
            flash('Please enter a paper ID', 'warning')
            return redirect(url_for('recommend'))

        logger.info(f"Recommendations for paper: {rid}, num_results: {npapers}")
        return redirect(url_for('rec_results', rid=rid, n=npapers))

    return render_template('get_recommend.html')


@app.route('/rec-results/<rid>/<int:n>')
def rec_results(rid, n):
    try:
        rid = str(rid).strip()
        dataorg = idf[idf['id'] == rid]

        if dataorg.empty:
            flash(f'Paper with ID {rid} not found', 'error')
            return redirect(url_for('recommend'))

        orgtitle = dataorg['title'].iloc[0] if 'title' in dataorg.columns else "Unknown Title"

        recommendations = get_recommendations(rid, n)
        if recommendations.empty:
            flash(f'No recommendations found for paper {rid}', 'info')
            return redirect(url_for('recommend'))

        answer = recommendations.to_dict(orient='index')
        return render_template('recoresults.html', props=answer, title=orgtitle)

    except Exception as e:
        logger.error(f"Error in rec_results: {str(e)}")
        flash('An error occurred while processing your request', 'error')
        return redirect(url_for('recommend'))


@app.route('/paper-info/<rid>')
def paper_info(rid):
    try:
        rid = str(rid).strip()
        ans = idf[idf['id'] == rid]

        if ans.empty:
            flash(f'Paper with ID {rid} not found', 'error')
            return redirect(url_for('search_byid'))

        ans = ans.to_dict('records')
        return render_template('paperinfo.html', anscol=ans)

    except Exception as e:
        logger.error(f"Error in paper_info: {str(e)}")
        flash('An error occurred while processing your request', 'error')
        return redirect(url_for('search_byid'))


@app.route('/results/<rname>/<int:n>')
def results(rname, n):
    try:
        rname = str(rname).strip()
        result = search_dataframe(df, rname, n)

        if result.empty:
            flash(f'No papers found matching "{rname}"', 'info')
            return redirect(url_for('searchname'))

        jsonresult = result.to_dict(orient='index')
        return render_template('search_result.html', props=jsonresult, name=rname)

    except Exception as e:
        logger.error(f"Error in results: {str(e)}")
        flash('An error occurred while processing your request', 'error')
        return redirect(url_for('searchname'))


@app.route('/recocluster/<id>')
def recocluster(id):
    try:
        fig = px.scatter(
            x=[1, 2, 3, 4],
            y=[1, 2, 3, 4],
            color=['Cluster 1', 'Cluster 2', 'Cluster 1', 'Cluster 2'],
            size=[10, 20, 15, 25],
            hover_name=['Paper 1', 'Paper 2', 'Paper 3', 'Paper 4'],
            title=f"Research Paper Clusters Visualization - Paper ID: {id}"
        )

        graph_html = pio.to_html(fig, full_html=False)
        return render_template('cluser_result.html', graph=graph_html)

    except Exception as e:
        logger.error(f"Error generating cluster visualization: {str(e)}")
        flash('Error generating cluster visualization. Please try again.', 'error')
        return redirect(url_for('paper_info', rid=id))


@app.route('/loading')
def loading():
    paper_id = request.args.get('paper_id', '')
    return render_template('loadingpage.html', rid=paper_id)


@app.route('/debug')
def debug():
    data_info = {
        'df_shape': df.shape,
        'idf_shape': idf.shape,
        'final_df_shape': final_df.shape,
        'df_columns': list(df.columns) if not df.empty else [],
        'df_sample': df.head(3).to_dict('records') if not df.empty else [],
        'tfidf_matrix_shape': tfidf_matrix.shape if tfidf_matrix is not None else 'Not created'
    }
    return render_template('debug.html', data_info=data_info)


@app.errorhandler(500)
def internal_error(error):
    logger.error(f"Internal server error: {str(error)}")
    return render_template('500.html'), 500


@app.errorhandler(404)
def not_found_error(error):
    return render_template('404.html'), 404


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 7860))
    debug = os.environ.get('DEBUG', 'False').lower() == 'true'

    logger.info(f"Starting application on port {port}, debug={debug}")
    app.run(host='0.0.0.0', port=port, debug=debug)
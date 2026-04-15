# German Podcast Complexity Analysis

This project investigates vocabulary difficulty and linguistic complexity in German podcasts with a focus on differences between informal and informational categories.

### Main libraries
Python requirement:
- `python>=3.12`

Dependencies:
- `adjusttext>=1.3.0`
- `faster-whisper>=1.1.1`
- `hanta>=1.1.2`
- `ipykernel>=6.29.5`
- `lexical-diversity>=0.1.1`
- `matplotlib>=3.10.8`
- `pandas>=3.0.2`
- `pyarrow>=20.0.0`
- `requests>=2.32.3`
- `scikit-learn>=1.8.0`
- `scipy>=1.17.1`
- `seaborn>=0.13.2`
- `setuptools<81`
- `spacy>=3.8,<3.9`
- `torch>=2.8.0`
- `tqdm>=4.67.1`

Running the full transcription and analysis pipeline also requires `de_core_news_sm` and FFmpeg installed to PATH.

## Project Structure

### data
Contains all datasets and metadata used throughout the project:

- `DAFlex.tsv` - DAFlex lexical resource
- `config.json` - pipeline configuration
- `derewo-v-ww-bll-320000g-2012-12-31-1.0` - DeReWo frequency lists
- `episode_metrics.csv` - episode-level metrics
- `lemmatized_transcripts.parquet` - lemmatized transcript corpus
- `podcast_classification_table.csv` - podcast type labels
- `podcast_complexity.csv` - computed complexity scores
- `podcast_table.csv` - podcast metadata table
- `transcripts/` - raw transcript texts


### transcription
Includes the full download and transcription pipeline. To download a similar dataset to the one used, it is required to provide a deep-learning-ready environment and enough disk size due to the possible size of the dataset and the transcription time. To allow for a transcription process with breaks, the arguments like model and RSS-feed list are stored in data/config.json and data/podcast_table.csv.

### vocabulary
Processing and analysis of vocabulary difficulty.

- `lemmatize.py`  
  - Converts raw transcripts into lemmatized format  
- `vocabulary.ipynb`  
  - CEFR-based vocabulary scores
  - Lexical coverage (top-N frequency bands)
  - General vocabulary statistics

### complexity
Linguistic complexity analysis.

Notebook includes computation of:
  - MTLD (lexical diversity)
  - Word entropy
  - POS entropy
  - Subordination index
  - Discourse particle rate
  - PCA-based composite complexity score


## Data Access

https://drive.google.com/file/d/1PfOjFk5-FWAG8_iCQULQUSmpzDKq8R6D/view?usp=drive_link

The above link includes the full transcribed dataset, as well as metadata files used for providing general data statistics like episode length or transcription time. The raw audio files are not provided due to file size and copyright. (The invidual podcasts folders should be moved into: datat/transcripts/)



## Authors

- Edward Beach  
- Moritz Lönker  

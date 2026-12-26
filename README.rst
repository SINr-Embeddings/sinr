=====
SINr
=====
|languages| |downloads| |license| |version| |cpython| |wheel| |python| |activity| |contributors|

*SINr* is an open-source tool to efficiently compute graph and word
embeddings. Its aim is to provide sparse interpretable vectors from a
graph structure. The dimensions of the vector produced are related to
the community structure detected in the graph. By leveraging the
relative connection of vertices to communities, *SINr* builds an
interpretable space. *SINr* is focused on providing tools to build and
interpret the embeddings produced.

*SINr* is a Python module relying on
`Networkit <https://networkit.github.io>`__ for the graph structure and
community detection. *SINr* also provides efficient implementations to
extract word co-occurrence graphs from large text corpora. One of the
strength of *SINr* is its ability to work with text and produce
interpretable word embeddings that are competitive with similar
approaches. For more details on the performances of *SINr* on downstream
evaluation tasks, please refer to the `Publications <#publications>`__
section.

Requirements
============

-  Python 3.10 or later
-  Pip

*SINr* is written in pure Python: no compiler is needed. Its dependencies
(notably `Networkit <https://networkit.github.io>`__) provide pre-built
wheels for the usual platforms.

Install
=======

.. code:: bash

   pip install sinr            # core: build and explore embeddings
   pip install "sinr[text]"    # + spaCy preprocessing (sinr.text.preprocess)
   pip install "sinr[eval]"    # + evaluation datasets and classifiers (pandas, xgboost)
   pip install "sinr[viz]"     # + plots (matplotlib)
   pip install "sinr[all]"     # everything above

Preprocessing with spaCy also requires a language model, for instance
``python -m spacy download en_core_web_sm``.

On macOS before 26, recent versions of Networkit (11.2.2 and later) have no
pre-built wheel, and building one from source fails unless ``libomp`` is
installed. Ask pip for a pre-built wheel: it then takes the latest Networkit
version that has one for your system (11.1 to 11.2.1 on macOS 14 and 15).

.. code:: bash

   pip install --only-binary networkit sinr

Or install ``libomp`` (``brew install libomp``) and let pip build Networkit.

Usage example
=============

To get started using *SINr* to build graph and word embeddings, have a
look at the `notebook <https://github.com/SINr-Embeddings/sinr/tree/main/notebooks>`_ 
directory.

Here is a minimum working example of *SINr*

.. code:: python

       import nltk # For textual resources

       import sinr.text.preprocess as ppcs
       from sinr.text.cooccurrence import Cooccurrence
       from sinr.text.pmi import pmi_filter
       import sinr.graph_embeddings as ge
       import sinr.text.evaluate as ev

       # Get a textual corpus
       # For example, texts from the Project Gutenberg electronic text archive,
       # hosted at http://www.gutenberg.org/
       nltk.download('gutenberg')
       gutenberg = nltk.corpus.gutenberg # contains 25,000 free electronic books
       file = open("my_corpus.txt", "w")
       file.write(gutenberg.raw())
       file.close()

       # Preprocess corpus
       vrt_maker = ppcs.VRTMaker(ppcs.Corpus(ppcs.Corpus.REGISTER_WEB,
                                             ppcs.Corpus.LANGUAGE_EN,
                                             "my_corpus.txt"),
                                             ".", n_jobs=8)
       vrt_maker.do_txt_to_vrt()
       sentences = ppcs.extract_text("my_corpus.vrt", min_freq=20)

       # Construct cooccurrence matrix
       c = Cooccurrence()
       c.fit(sentences, window=5)
       c.matrix = pmi_filter(c.matrix)
       c.save("my_cooc_matrix.pk")

       # Train SINr model
       model = ge.SINr.load_from_cooc_pkl("my_cooc_matrix.pk")
       commu = model.detect_communities(gamma=10)
       model.extract_embeddings(commu)

       # Construct SINrVectors to manipulate the model
       sinr_vec = ge.InterpretableWordsModelBuilder(model,
                                                    'my_sinr_vectors',
                                                    n_jobs=8,
                                                    n_neighbors=25).build()
       sinr_vec.save()

       # Sparsify vectors for better interpretability and performances
       sinr_vec.sparsify(100)

       # Evaluate the model with the similarity task
       print('\nResults of the similarity evaluation :')
       print(ev.similarity_MEN_WS353_SCWS(sinr_vec))

       # Explore word vectors and dimensions of the model
       print("\nDimensions activated by the word 'apple' :")
       print(sinr_vec.get_obj_stereotypes('apple', topk_dim=5, topk_val=3))

       print("\nWords similar to 'apple' :")
       print(sinr_vec.most_similar('apple'))

       # Load an existing SinrVectors object
       sinr_vec = ge.SINrVectors('my_sinr_vectors')
       sinr_vec.load()

Documentation
=============

The documentation for *SINr* is `available
online <https://sinr-embeddings.github.io/sinr/index.html>`__.

Contributing
============

Pull requests are welcome. For major changes, please open an issue first
to disccus the changes to be made.

License
=======

Released under `CeCILL 2.1 <https://cecill.info/>`__, see `LICENSE <https://github.com/SINr-Embeddings/sinr/blob/main/LICENSE>`__ for more details.

Publications
============

*SINr* is currently maintained at the *University of Le Mans*. If you
find *SINr* useful for your own research, please cite the appropriate
papers from the list below. Publications can also be found on
`publications page in the
documentation <https://sinr-embeddings.github.io/sinr/publications.html>`__.

**Journal article on SINr, in-depth presentation and evaluation** *(preferred citation for method & python library)*

- Thibault Prouteau, Nicolas Dugué, Simon Guillot
  From Communities to Interpretable Network and Word Embedding: 
  an Unified Approach. Journal of Complex Networks, 2024, 12 (6),
  (\`10.1093/comnet/cnae034 <https://dx.doi.org/10.1093/comnet/cnae034>`__ \).
  `⟨hal-04829653⟩ <https://hal.science/hal-04829653v1>`__

=======


**Initial SINr paper, 2021**

-  Thibault Prouteau, Victor Connes, Nicolas Dugué, Anthony Perez,
   Jean-Charles Lamirel, et al.. SINr: Fast Computing of Sparse
   Interpretable Node Representations is not a Sin!. Advances in
   Intelligent Data Analysis XIX, 19th International Symposium on
   Intelligent Data Analysis, IDA 2021, Apr 2021, Porto, Portugal.
   pp.325-337,
   ⟨\ `10.1007/978-3-030-74251-5_26 <https://dx.doi.org/10.1007/978-3-030-74251-5_26>`__\ ⟩.
   `⟨hal-03197434⟩ <https://hal.science/hal-03197434>`__

**Interpretability of SINr embedding**

-  Thibault Prouteau, Nicolas Dugué, Nathalie Camelin, Sylvain Meignier.
   Are Embedding Spaces Interpretable? Results of an Intrusion Detection
   Evaluation on a Large French Corpus. LREC 2022, Jun 2022, Marseille,
   France. `⟨hal-03770444⟩ <https://hal.science/hal-03770444>`__

**Sparsity of SINr embedding**

-  Simon Guillot, Thibault Prouteau, Nicolas Dugué.
   Sparser is better: one step closer to word embedding interpretability.
   IWCS 2023, Nancy, France.
   `⟨hal-04321407⟩ <https://hal.science/hal-04321407>`__

**Filtering dimensions of SINr embedding**

-  Anna Béranger, Nicolas Dugué, Simon Guillot, Thibault Prouteau.
   Filtering communities in word co-occurrence networks to foster the
   emergence of meaning. Complex Networks 2023, Menton, France.
   `⟨hal-04398742⟩ <https://hal.science/hal-04398742>`__

**SINr library**

-  Thibault Prouteau, Nicolas Dugué, Simon Guillot, Anthony Perez.
   SINr: a python package to train interpretable word and graph embeddings.
   French Regional Conference on Complex Systems, May 2023, Le Havre, France. pp.215, 
   `⟨10.5281/zenodo.7957531⟩ <https://dx.doi.org/10.5281/zenodo.7957531>`. `⟨hal-04113024⟩ <https://hal.science/hal-04113024v1>`__ 

=======

Seemantics - french game based on SINr embeddings
=================================================

💡 **Semiolex : devinez les mots, éclairez les algorithmes**

Jouez et participez à notre travail de recherche sur les embeddings interprétables : <https://semiolex.univ-lemans.fr/>
   
   
.. |languages| image:: https://img.shields.io/github/languages/count/SINr-Embeddings/sinr
.. |downloads| image:: https://img.shields.io/pypi/dm/sinr
.. |license| image:: https://img.shields.io/pypi/l/sinr?color=green
.. |version| image:: https://img.shields.io/pypi/v/sinr
.. |cpython| image:: https://img.shields.io/pypi/implementation/sinr
.. |wheel| image:: https://img.shields.io/pypi/wheel/sinr
.. |python| image:: https://img.shields.io/pypi/pyversions/sinr
.. |activity| image:: https://img.shields.io/github/commit-activity/y/SINr-Embeddings/sinr
.. |contributors| image:: https://img.shields.io/github/contributors/SINr-Embeddings/sinr


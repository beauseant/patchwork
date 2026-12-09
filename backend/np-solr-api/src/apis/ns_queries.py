"""
This script defines a Flask RESTful namespace for managing Solr queries.

Author: Lorena Calvo-Bartolomé
Date: 13/04/2023
"""

from flask_restx import Namespace, Resource, reqparse
from src.core.clients.np_solr_client import NPSolrClient

# ======================================================
# Define namespace for managing queries
# ======================================================
api = Namespace(
    'Queries', description='Specfic Solr queries.')

# ======================================================
# Namespace variables
# ======================================================
# Create Solr client
sc = NPSolrClient(api.logger)

# ======================================================
# Auxiliary functions
# ======================================================
def get_model_collection_by_cpv_granularity(cpv, granularity, models_lst):
    """
    Get the appropriate model collection name based on CPV code and granularity.
    
    Parameters:
    -----------
    cpv : str
        The CPV code to filter models by
    granularity : str
        Either 'high' or 'low' to determine which granularity value to select
    models_lst : list
        List of available model names
        
    Returns:
    --------
    tuple
        (model_collection_name, error_message, status_code)
        If successful: (model_name, None, 200)
        If error: (None, error_message, error_code)
    """
    # Filter models that match the given CPV code
    matching_models = [int(model.split('_')[2]) for model in models_lst 
                      if len(model.split('_')) >= 3 and model.split('_')[1] == cpv]
    
    if not matching_models:
        return None, f"No models found for CPV code: {cpv}", 404
    
    if granularity == 'high':
        granularity_value = max(matching_models)
    else:  # granularity == 'low'
        granularity_value = min(matching_models)
    
    model_collection = f"0_{cpv}_{granularity_value}_topics"
    return model_collection, None, 200

# Define parsers to take inputs from user
q1_parser = reqparse.RequestParser()
q1_parser.add_argument(
    'corpus_collection', help='Name of the corpus collection', required=True)
q1_parser.add_argument(
    'doc_id', help='ID of the document whose doc-topic distribution associated to a specific model is to be retrieved', required=True)
q1_parser.add_argument(
    'model_name', help='Name of the model reponsible for the creation of the doc-topic distribution to be retrieved', required=True)

q2_parser = reqparse.RequestParser()
q2_parser.add_argument(
    'corpus_collection', help='Name of the corpus collection', required=True)

q3_parser = reqparse.RequestParser()
q3_parser.add_argument(
    'collection', help='Name of the collection', required=True)

q5_parser = reqparse.RequestParser()
q5_parser.add_argument(
    'corpus_collection', help='Name of the corpus collection', required=True)
q5_parser.add_argument(
    'model_name', help='Name of the model reponsible for the creation of the doc-topic distribution', required=True)
q5_parser.add_argument(
    'doc_id', help="ID of the document whose similarity is going to be checked against all other documents in 'corpus_collection'", required=True)
q5_parser.add_argument(
    'start', help='Specifies an offset (by default, 0) into the responses at which Solr should begin displaying content', required=False)
q5_parser.add_argument(
    'rows', help='Controls how many rows of responses are displayed at a time (default value: maximum number of docs in the collection)', required=False)

q6_parser = reqparse.RequestParser()
q6_parser.add_argument(
    'corpus_collection', help='Name of the corpus collection', required=True)
q6_parser.add_argument(
    'doc_id', help="ID of the document whose metadata is going to be retrieved'", required=True)

q7_parser = reqparse.RequestParser()
q7_parser.add_argument(
    'corpus_collection', help='Name of the corpus collection', required=True)
q7_parser.add_argument(
    'string', help="String to be search in the SearcheableField field'", required=True)
q7_parser.add_argument(
    'start', help='Specifies an offset (by default, 0) into the responses at which Solr should begin displaying content', required=False)
q7_parser.add_argument(
    'rows', help='Controls how many rows of responses are displayed at a time (default value: maximum number of docs in the collection)', required=False)

###
q8_parser = reqparse.RequestParser()
q8_parser.add_argument(
    'cpv', help='CPV code of the topic model', required=True)
q8_parser.add_argument(
    'granularity', help='Granularity level of the topic model', required=True, choices=['high', 'low'])
q8_parser.add_argument(
    'start', help='Specifies an offset (by default, 0) into the responses at which Solr should begin displaying content', required=False)
q8_parser.add_argument(
    'rows', help='Controls how many rows of responses are displayed at a time (default value: maximum number of docs in the collection)', required=False)

##
q9_parser = reqparse.RequestParser()
q9_parser.add_argument(
    'corpus_collection', help='Name of the corpus collection', required=True)
q9_parser.add_argument(
    'cpv', help='CPV code of the topic model', required=True)
q9_parser.add_argument(
    'granularity', help='Granularity level of the topic model', required=True, choices=['high', 'low'])
q9_parser.add_argument(
    'topic_id', help="ID of the topic whose top documents are being searched", required=True)
q9_parser.add_argument(
    'start', help='Specifies an offset (by default, 0) into the responses at which Solr should begin displaying content', required=False)
q9_parser.add_argument(
    'rows', help='Controls how many rows of responses are displayed at a time (default value: maximum number of docs in the collection)', required=False)

##
q10_parser = reqparse.RequestParser()
q10_parser.add_argument(
    'cpv', help='CPV code of the topic model', required=True)
q10_parser.add_argument(
    'granularity', help='Granularity level of the topic model', required=True, choices=['high', 'low'])
q10_parser.add_argument(
    'start', help='Specifies an offset (by default, 0) into the responses at which Solr should begin displaying content', required=False)
q10_parser.add_argument(
    'rows', help='Controls how many rows of responses are displayed at a time (default value: maximum number of docs in the collection)', required=False)

##
q14_parser = reqparse.RequestParser()
q14_parser.add_argument(
    'corpus_collection', help='Name of the corpus collection', required=True)
q14_parser.add_argument(
    'cpv', help='CPV code of the topic model', required=True)
q14_parser.add_argument(
    'granularity', help='Granularity level of the topic model', required=True, choices=['high', 'low'])
q14_parser.add_argument(
    'text_to_infer', help="Text to be inferred", required=True)
q14_parser.add_argument(
    'start', help='Specifies an offset (by default, 0) into the responses at which Solr should begin displaying content', required=False)
q14_parser.add_argument(
    'rows', help='Controls how many rows of responses are displayed at a time (default value: maximum number of docs in the collection)', required=False)
q14_parser.add_argument(
    'filter_cpv', help='Optional. Keep only documents whose original (PLACE) CPV codes start with this prefix (e.g. 79)', required=False)

q20_parser = reqparse.RequestParser()
q20_parser.add_argument(
    'corpus_collection', help='Name of the corpus collection', required=True)
q20_parser.add_argument(
    'cpv', help='CPV code of the topic model', required=True)
q20_parser.add_argument(
    'granularity', help='Granularity level of the topic model', required=True, choices=['high', 'low'])
q20_parser.add_argument(
    'word', help="Word to search for documents that are similar to it.", required=True)
q20_parser.add_argument(
    'start', help='Specifies an offset (by default, 0) into the responses at which Solr should begin displaying content', required=False)
q20_parser.add_argument(
    'rows', help='Controls how many rows of responses are displayed at a time (default value: maximum number of docs in the collection)', required=False)

q21_parser = reqparse.RequestParser()
q21_parser.add_argument(
    'corpus_collection', help='Name of the corpus collection', required=True)
q21_parser.add_argument(
    'free_text', help="Document (free text) to search for documents that are similar to it.", required=True)
q21_parser.add_argument(
    "keyword", 
    help="An optional keyword used for filtering documents. If provided, the search will return documents that contain this keyword in addition to semantic similarity.", 
    required=False)
q21_parser.add_argument(
    'start', help='Specifies an offset (by default, 0) into the responses at which Solr should begin displaying content', required=False)
q21_parser.add_argument(
    'rows', help='Controls how many rows of responses are displayed at a time (default value: maximum number of docs in the collection)', required=False)
q21_parser.add_argument(
    'filter_cpv', help='Optional. Keep only documents whose original (PLACE) CPV codes start with this prefix (e.g. 79)', required=False)

#### TODO revise
q22_parser = reqparse.RequestParser()
q22_parser.add_argument(
    'text_to_infer',
    help='Input text to be inferred. Separate multiple texts with commas.',
    required=True
)
q22_parser.add_argument(
    'cpv',
    help='The first two digits of the CPV code corresponding to the text.',
    required=False
)
q22_parser.add_argument(
    'granularity', help='Granularity level of the topic model', required=True, choices=['high', 'low'])
q22_parser.add_argument(
    'model_name',
    help="Model to be used for the inference in case 'cpv' and 'granularity' are not provided.",
    required=False
)

q30_parser = reqparse.RequestParser()
q30_parser.add_argument(
    'corpus_collection', help='Name of the corpus collection', required=True)
q30_parser.add_argument(
    'year', help='Calendar year (UTC) to filter documents by their date field', required=True)
q30_parser.add_argument(
    'start', help='Specifies an offset (by default, 0) into the responses at which Solr should begin displaying content', required=False)
q30_parser.add_argument(
    'rows', help='Controls how many rows of responses are displayed at a time (default value: maximum number of docs in the collection)', required=False)

q31_parser = reqparse.RequestParser()
q31_parser.add_argument(
    'corpus_collection', help='Name of the corpus collection', required=True)

q32_parser = reqparse.RequestParser()
q32_parser.add_argument(
    'corpus_collection', help='Name of the corpus collection', required=True)
q32_parser.add_argument(
    'start', help='Specifies an offset (by default, 0) into the responses at which Solr should begin displaying content', required=False)
q32_parser.add_argument(
    'rows', help='Controls how many rows of responses are displayed at a time (default value: maximum number of docs in the collection)', required=False)
q32_parser.add_argument(
    'sort_by_order', help='Sort criteria as comma-separated field:order pairs (e.g., "date:desc,title:asc"). Default: "date:desc"', required=False, default='date:desc')
q32_parser.add_argument(
    'start_year', help='Start year for filtering documents by date', required=False, type=int)
q32_parser.add_argument(
    'end_year', help='End year for filtering documents by date', required=False, type=int)
q32_parser.add_argument(
    'keyword', help='Keyword to search in the searchable field (default: *)', required=False, default='*')
q32_parser.add_argument(
    'searchable_field', help='Field to search the keyword in (default: *)', required=False, default='*')
q32_parser.add_argument(
    'filter_cpv', help='Optional. Keep only documents whose original (PLACE) CPV codes start with this prefix (e.g. 79)', required=False)

@api.route('/getThetasDocById/')
class getThetasDocById(Resource):
    @api.doc(parser=q1_parser)
    def get(self):
        args = q1_parser.parse_args()
        corpus_collection = args['corpus_collection']
        doc_id = args['doc_id']
        model_name = args['model_name']

        try:
            return sc.do_Q1(corpus_col=corpus_collection,
                            doc_id=doc_id,
                            model_name=model_name)
        except Exception as e:
            return str(e), 500


@api.route('/getCorpusMetadataFields/')
class getCorpusMetadataFields(Resource):
    @api.doc(parser=q2_parser)
    def get(self):
        args = q2_parser.parse_args()
        corpus_collection = args['corpus_collection']
        try:
            return sc.do_Q2(corpus_col=corpus_collection)
        except Exception as e:
            return str(e), 500


@api.route('/getNrDocsColl/')
class getNrDocsColl(Resource):
    @api.doc(parser=q3_parser)
    def get(self):
        args = q3_parser.parse_args()
        collection = args['collection']
        try:
            return sc.do_Q3(col=collection)
        except Exception as e:
            return str(e), 500


@api.route('/getDocsWithHighSimWithDocByid/')
class getDocsWithHighSimWithDocByid(Resource):
    @api.doc(parser=q5_parser)
    def get(self):
        args = q5_parser.parse_args()
        corpus_collection = args['corpus_collection']
        model_name = args['model_name']
        doc_id = args['doc_id']
        start = args['start']
        rows = args['rows']

        try:
            return sc.do_Q5(corpus_col=corpus_collection,
                            model_name=model_name,
                            doc_id=doc_id,
                            start=start,
                            rows=rows)
        except Exception as e:
            return str(e), 500


@api.route('/getMetadataDocById/')
class getMetadataDocById(Resource):
    @api.doc(parser=q6_parser)
    def get(self):
        args = q6_parser.parse_args()
        corpus_collection = args['corpus_collection']
        doc_id = args['doc_id']

        try:
            return sc.do_Q6(corpus_col=corpus_collection,
                            doc_id=doc_id)
        except Exception as e:
            return str(e), 500


@api.route('/getDocsWithString/')
class getDocsWithString(Resource):
    @api.doc(parser=q7_parser)
    def get(self):
        args = q7_parser.parse_args()
        corpus_collection = args['corpus_collection']
        string = args['string']
        start = args['start']
        rows = args['rows']

        try:
            return sc.do_Q7(corpus_col=corpus_collection,
                            string=string,
                            start=start,
                            rows=rows)
        except Exception as e:
            return str(e), 500


@api.route('/getTopicsLabels/')
class getTopicsLabels(Resource):
    @api.doc(parser=q8_parser)
    def get(self):
        args = q8_parser.parse_args()
        
        models_lst, code = sc.list_model_collections()
        
        if code != 200:
            return "Error retrieving model collections.", code
        
        # models have the form "0_45_6_topics" -> "iter_cpv_topics"
        # make a list of dictionaries with key cpv and value granularity
        # assume 0 as id and map cpv and granularity. If granularity is 'high' take the higher value, if 'low' the lower one.
        # @TODO: there should be a better way for the naming convention of the models; right now two models could have the same name for different collections unless we assume just one collection which is not really scalable
        cpv = args['cpv']
        granularity = args['granularity']
        
        # Get the appropriate model collection using auxiliary function
        model_collection, error_msg, status_code = get_model_collection_by_cpv_granularity(
            cpv, granularity, models_lst)
        
        if error_msg:
            return error_msg, status_code
        
        start = args['start']
        rows = args['rows']

        try:
            return sc.do_Q8(model_col=model_collection,
                            start=start,
                            rows=rows)
        except Exception as e:
            return str(e), 500

@api.route('/getTopicTopDocs/')
class getTopicTopDocs(Resource):
    @api.doc(parser=q9_parser)
    def get(self):
        args = q9_parser.parse_args()
        corpus_collection = args['corpus_collection']
        cpv = args['cpv']
        granularity = args['granularity']
        topic_id = args['topic_id']
        start = args['start']
        rows = args['rows']

        models_lst, code = sc.get_corpus_models(corpus_col=corpus_collection)
        if code != 200:
            return "Error retrieving model collections for the corpus.", code
        model_name, error_msg, status_code = get_model_collection_by_cpv_granularity(
            cpv, granularity, models_lst)
        if error_msg:
            return error_msg, status_code

        try:
            return sc.do_Q9(corpus_col=corpus_collection,
                            model_name=model_name,
                            topic_id=topic_id,
                            start=start,
                            rows=rows)
        except Exception as e:
            return str(e), 500


@api.route('/getModelInfo/')
class getModelInfo(Resource):
    @api.doc(parser=q10_parser)
    def get(self):
        args = q10_parser.parse_args()
        cpv = args['cpv']
        granularity = args['granularity']

        start = args['start']
        rows = args['rows']
        
        models_lst, code = sc.list_model_collections()
        if code != 200:
            return "Error retrieving model collections.", code
        model_collection, error_msg, status_code = get_model_collection_by_cpv_granularity(
            cpv, granularity, models_lst)
        if error_msg:
            return error_msg, status_code
        
        try:
            return sc.do_Q10(model_col=model_collection,
                             start=start,
                             rows=rows,
                             only_id=False)
        except Exception as e:
            return str(e), 500


@api.route('/getDocsSimilarToFreeTextTM/')
class getDocsSimilarToFreeTextTM(Resource):
    @api.doc(parser=q14_parser)
    def get(self):
        args = q14_parser.parse_args()
        corpus_collection = args['corpus_collection']
        cpv = args['cpv']
        granularity = args['granularity']
        text_to_infer = args['text_to_infer']
        start = args['start']
        rows = args['rows']
        
        models_lst, code = sc.get_corpus_models(corpus_col=corpus_collection)
        if code != 200:
            return "Error retrieving model collections for the corpus.", code
        model_name, error_msg, status_code = get_model_collection_by_cpv_granularity(
            cpv, granularity, models_lst)
        if error_msg:
            return error_msg, status_code

        try:
            return sc.do_Q14(corpus_col=corpus_collection,
                             model_name=model_name,
                             text_to_infer=text_to_infer,
                             start=start,
                             rows=rows,
                             filter_cpv=args['filter_cpv'])
        except Exception as e:
            return str(e), 500


@api.route('/getDocsRelatedToWord/')
class getDocsRelatedToWord(Resource):
    @api.doc(parser=q20_parser)
    def get(self):
        args = q20_parser.parse_args()
        corpus_collection = args['corpus_collection']
        cpv = args['cpv']
        granularity = args['granularity']
        search_word = args['word']
        start = args['start']
        rows = args['rows']

        models_lst, code = sc.get_corpus_models(corpus_col=corpus_collection)
        if code != 200:
            return "Error retrieving model collections for the corpus.", code
        model_name, error_msg, status_code = get_model_collection_by_cpv_granularity(
            cpv, granularity, models_lst)
        if error_msg:
            return error_msg, status_code

        try:
            return sc.do_Q20(
                corpus_col=corpus_collection,
                model_name=model_name,
                search_word=search_word,
                embedding_model="word2vec",
                start=start,
                rows=rows
            )
        except Exception as e:
            return str(e), 500


@api.route('/getDocsSimilarToFreeTextEmb/')
class getDocsSimilarToFreeTextEmb(Resource):
    @api.doc(parser=q21_parser)
    def get(self):
        args = q21_parser.parse_args()
        corpus_collection = args['corpus_collection']
        doc = args['free_text']
        start = args['start']
        rows = args['rows']
        try:
            return sc.do_Q21(
                corpus_col=corpus_collection,
                search_doc=doc,
                embedding_model="bert",
                start=start,
                rows=rows,
                filter_cpv=args['filter_cpv']
            )
        except Exception as e:
            return str(e), 500
        
@api.route('/inferTopicInformation/')
class inferTopicInformation(Resource):
    @api.doc(parser=q22_parser)
    def get(self):
        args = q22_parser.parse_args()
        
        if args['cpv'] is None and args['model_name'] is None:
            return "CPV code or model name not provided.", 500

        if args['cpv'] is not None and args['granularity'] is not None:
            cpv = args['cpv']
            granularity = args['granularity']
            models_lst, code = sc.list_model_collections()
            if code != 200:
                return "Error retrieving model collections.", code
            model_name, error_msg, status_code = get_model_collection_by_cpv_granularity(
                cpv, granularity, models_lst)
            if error_msg:
                return error_msg, status_code
            
        else:
            model_name = args['model_name']
            
        text_to_infer = args['text_to_infer']

        try:
            return sc.do_Q22(model_name=model_name, text_to_infer=text_to_infer)
        except Exception as e:
            return str(e), 500

@api.route('/getDocsByYear/')
class getDocsByYear(Resource):
    @api.doc(parser=q30_parser)
    def get(self):
        args = q30_parser.parse_args()
        corpus_collection = args['corpus_collection']
        year = args['year']
        start = args['start']
        rows = args['rows']

        try:
            return sc.do_Q30(corpus_col=corpus_collection,
                             year=int(year),
                             start=start,
                             rows=rows)
        except Exception as e:
            return str(e), 500
        
@api.route('/getAllYears/')
class getAllYears(Resource):
    @api.doc(parser=q31_parser)
    def get(self):
        args = q31_parser.parse_args()
        corpus_collection = args['corpus_collection']

        try:
            return sc.do_Q31(corpus_col=corpus_collection)
        except Exception as e:
            return str(e), 500


@api.route('/getDocsByYearAugmented/')
class getDocsByYearAugmented(Resource):
    @api.doc(parser=q32_parser)
    def get(self):
        args = q32_parser.parse_args()
        corpus_collection = args['corpus_collection']
        start = args['start']
        rows = args['rows']
        sort_by_order_str = args['sort_by_order']
        start_year = int(args['start_year']) if args['start_year'] else None
        end_year = int(args['end_year']) if args['end_year'] else None
        keyword = args['keyword']
        searchable_field = args['searchable_field']
        
        # Convert sort_by_order string to List[Tuple[str, str]] format expected by do_Q32
        # Format: "field1:order1,field2:order2" -> [("field1", "order1"), ("field2", "order2")]
        sort_by_order = []
        if sort_by_order_str:
            for sort_item in sort_by_order_str.split(','):
                if ':' in sort_item:
                    field, order = sort_item.strip().split(':', 1)
                    sort_by_order.append((field.strip(), order.strip()))
                else:
                    # Default to 'desc' if no order specified
                    sort_by_order.append((sort_item.strip(), 'desc'))
        else:
            # Default sort
            sort_by_order = [("date", "desc")]
        
        try:
            return sc.do_Q32(
                corpus_col=corpus_collection,
                start=start,
                rows=rows,
                sort_by_order=sort_by_order,
                start_year=start_year,
                end_year=end_year,
                keyword=keyword,
                searchable_field=searchable_field,
                filter_cpv=args['filter_cpv']
            )
        except Exception as e:
            return str(e), 500
#!/usr/bin/env python

from optparse import OptionParser
import os, logging, re
import collections
import numpy as np


def preprocess(line):
    ## get rid of the staff at the end of the line
    line = line.rstrip()
    ## lower case
    line = line.lower()
    ## remove everything except characters and white space
    line = re.sub("[^a-z ]", '', line)

    tokens = line.split()
    ## update this when working with trigrams
    ## you can also change the preprocessing (keep numbers, do not lower case, etc.)
    tokens = ['$$'+token+'$$' for token in tokens]  # Two $ for trigrams
    
    return tokens



def create_model(path):
    ## This is just some Python magic ...
    ## unigrams will return 0 if the key doesn't exist
    unigrams = collections.defaultdict(int)
    ## bigrams for trigram model
    bigrams = collections.defaultdict(lambda: collections.defaultdict(int))
    ## trigrams will return 0 if the key doesn't exist
    trigrams = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(int)))

    f = open(path, 'r',  encoding="utf8")
    ## You shouldn't visit a token more than once
    for l in f.readlines():
        tokens = preprocess(l)
        
        if len(tokens) == 0:
            continue
        for token in tokens:
            ########################################
            ## YOUR CODE GOES HERE
            ## Update the counts for unigrams, bigrams, and trigrams
            ########################################   
            # Count unigrams (individual characters)
            for char in token:
                unigrams[char] += 1
            
            # Count bigrams (pairs of consecutive characters)
            for i in range(len(token) - 1):
                char1 = token[i]
                char2 = token[i + 1]
                bigrams[char1][char2] += 1
            
            # Count trigrams (triples of consecutive characters)
            for i in range(len(token) - 2):
                char1 = token[i]
                char2 = token[i + 1]
                char3 = token[i + 2]
                trigrams[char1][char2][char3] += 1



    ####################################################     
            
            
    vocab_size = len(unigrams)  # Use actual vocabulary size instead of hardcoded 26
    #print("unigrams: {}".format(unigrams))
    ## After calculating the counts, calculate the smoothed log probabilities
    # here, prob['a']['b']['c'] means probability of 'c' given 'ab', prob['a']['b']['c'] = count('abc')/count('ab')
    prob = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(int)))     
    all_chars = list(unigrams.keys()) #or all_chars = 'abcdefghizklmnopqrstuvwxyz$'
    #print("all_chars: {}".format(all_chars))
    
    
    for c1 in all_chars:
        for c2 in all_chars:
            for c3 in all_chars:
                prob[c1][c2][c3] = np.log( (trigrams[c1][c2][c3]+1)/(bigrams[c1][c2] + vocab_size) )
    
    #print("prob: {}".format(prob))
    ## return the actual model   
    return prob

    """
    for c in ['a', 'w']:
        print ("============================================================")
        print ("Count of %4s in %s: %6s\t(from unigrams dictionary, before calculating the smoothed log probabilities)" % ("'"+c+"'", path, unigrams[c]))
        counts = 0
        for c2 in bigrams[c]:
            print ("Count of %s%s in %s: %6s\t(from bigrams  dictionary, before calculating the smoothed log probabilities)" % ("'"+c, c2+"'", path, bigrams[c][c2]))
            counts += bigrams[c][c2]
        print ("============================================================")
        # This assert statment will abort the execution unless the count of c equals the sum of the counts of all bigrams that start with c
        # When you are developing, adding this kind of asserts may help you catching bugs early.
        assert unigrams[c] == counts
    """

def calculate_text_probability(tokens, model):
    """Calculate the log probability of a sequence of tokens given a trigram model."""
    total_log_prob = 0.0
    
    for token in tokens:
        # Calculate probability for each trigram in the token
        for i in range(len(token) - 2):
            char1 = token[i]
            char2 = token[i + 1]
            char3 = token[i + 2]
            
            # Get the log probability from the model
            if char1 in model and char2 in model[char1] and char3 in model[char1][char2]:
                total_log_prob += model[char1][char2][char3]
            else:
                # If trigram not seen, use a very small probability (log of small number)
                total_log_prob += -20.0  # log(2e-9) ≈ -20
    
    return total_log_prob

def predict(file, model_en, model_es, max_tokens=None):
    
    #if language == "en": model = model_en
    #else: model = model_es
    
    prediction = None
    prob_en = 0.0
    prob_es = 0.0

      
    
    f = open(file, 'r',  encoding="utf8")
    ## You shouldn't visit a token more than once
    ########################################
    ## YOUR CODE GOES HERE    
    ## - remember to do exactly the same preprocessing you did when creating the model
    ## - you may want to use an additional method to calculate the probablity of a text given a model
    ######################################## 
    
    # Process the file and calculate probabilities
    all_tokens = []
    for line in f.readlines():
        tokens = preprocess(line)
        if len(tokens) > 0:
            all_tokens.extend(tokens)
            # Limit tokens if max_tokens is specified
            if max_tokens and len(all_tokens) >= max_tokens:
                all_tokens = all_tokens[:max_tokens]
                break
    
    f.close()
    
    # Calculate log probabilities for both models
    prob_en = calculate_text_probability(all_tokens, model_en)
    prob_es = calculate_text_probability(all_tokens, model_es)
    
    prediction = "English" if prob_en > prob_es else "Spanish"    
    return prediction


def main(en_tr, es_tr, folder_te):
    ## DO NOT CHANGE THIS METHOD

    ## STEP 1: create a model for English with en_tr
    model_en = create_model(en_tr)

    ## STEP 2: create a model for Spanish with es_tr
    model_es = create_model(es_tr)

    ## STEP 3: loop through all the files in folder_te and print prediction
    folder = os.path.join(folder_te, "en")
    print ("Prediction for English documents in test:")
    for f in os.listdir(folder):
        f_path =  os.path.join(folder, f)
        print ("%s\t%s" % (f, predict(f_path, model_en, model_es)))        
        
    
    folder = os.path.join(folder_te, "es")
    print ("\nPrediction for Spanish documents in test:")
    for f in os.listdir(folder):
        f_path =  os.path.join(folder, f)
        print ("%s\t%s" % (f, predict(f_path, model_en, model_es)))

        


if __name__ == "__main__":
    ## DO NOT CHANGE THIS CODE

    usage = "usage: %prog [options] EN_TR ES_TR FOLDER_TE"
    parser = OptionParser(usage=usage)

    parser.add_option("-d", "--debug", action="store_true",
                      help="turn on debug mode")

    (options, args) = parser.parse_args()
    if len(args) != 3:
        parser.error("Please provide required arguments")

    if options.debug:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.CRITICAL)

    main(args[0], args[1], args[2])

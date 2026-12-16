import math
import re
import numpy as np


def determinant(matrix):
    n = len(matrix)
    if n == 0:
        raise ValueError("Пустая матрица")
    for row in matrix:
        if len(row) != n:
            raise ValueError("Матрица должна быть квадратной")

    a = []
    for row in matrix:
        new_row = []
        for x in row:
            new_row.append(float(x))
        a.append(new_row)

    sign = 1
    for i in range(n):
        max_row = i
        for j in range(i + 1, n):
            if abs(a[j][i]) > abs(a[max_row][i]):
                max_row = j
        if a[max_row][i] == 0:
            return 0.0

        if max_row != i:
            temp = a[i]
            a[i] = a[max_row]
            a[max_row] = temp
            sign = sign * (-1)

        for j in range(i + 1, n):
            k = a[j][i] / a[i][i]
            for m in range(i, n):
                a[j][m] = a[j][m] - k * a[i][m]

    result = sign
    for i in range(n):
        result = result * a[i][i]
    return float(result)


def solve_cramer(matrix, rhs, tol=1e-10):
    n = len(matrix)
    if n == 0:
        raise ValueError("Пустая матрица")
    for row in matrix:
        if len(row) != n:
            raise ValueError("Матрица должна быть квадратной")
    if len(rhs) != n:
        raise ValueError("Неправильный размер вектора")
    if tol < 0:
        raise ValueError("tol должен быть неотрицательным")

    det = determinant(matrix)
    if abs(det) <= tol:
        raise ValueError("Определитель равен нулю")
    answer = []
    for i in range(n):
        new_matrix = []
        for row in matrix:
            new_row = []
            for x in row:
                new_row.append(float(x))
            new_matrix.append(new_row)
        for j in range(n):
            new_matrix[j][i] = rhs[j]
        x = determinant(new_matrix) / det
        answer.append(x)
    return answer


def change_coordinates(vector, basis):
    return solve_cramer(basis, vector)


def tokenize(text):
    return re.findall(r"[a-z]+", text.casefold())


def build_vocabulary(documents):
    if len(documents) == 0:
        raise ValueError("Documents list is empty")
    words = set()
    for document in documents:
        words.update(tokenize(document))
    sorted_words = sorted(words)
    return {word: index for index, word in enumerate(sorted_words)}


def term_frequency(tokens, vocabulary):
    result = np.zeros(len(vocabulary), dtype = float)
    if len(tokens) == 0:
        return result
    for word in tokens:
        if word in vocabulary:
            result[vocabulary[word]] += 1
    return result / len(tokens)


def inverse_document_frequency(documents, vocabulary):
    n = len(documents)
    if n == 0:
        raise ValueError("Documents list is empty")
    result = np.zeros(len(vocabulary), dtype = float)
    tokenized_documents = [set(tokenize(document)) for document in documents]
    for word, index in vocabulary.items():
        df = sum(word in tokens for tokens in tokenized_documents)
        result[index] = math.log((n + 1) / (df + 1)) + 1
    return result


def tfidf_transform(documents, vocabulary, idf):
    result = np.zeros((len(documents), len(vocabulary)), dtype = float)
    for i, document in enumerate(documents):
        tokens = tokenize(document)
        tf = term_frequency(tokens, vocabulary)
        result[i] = tf * idf
    return result


def tfidf_fit(documents):
    vocabulary = build_vocabulary(documents)
    idf = inverse_document_frequency(documents, vocabulary)
    matrix = tfidf_transform(documents, vocabulary, idf)
    return vocabulary, idf, matrix


def cosine_similarity(a, b):
    norm_a = np.sqrt(np.sum(a * a))
    norm_b = np.sqrt(np.sum(b * b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(np.sum(a * b) / (norm_a * norm_b))


def rank_documents(query, matrix, vocabulary, idf, top_k = 3):
    if top_k < 0:
        raise ValueError("top_k must be non-negative")
    tokens = tokenize(query)
    tf = term_frequency(tokens, vocabulary)
    query_vector = tf * idf
    scores = []
    for i in range(len(matrix)):
        score = cosine_similarity(query_vector, matrix[i])
        scores.append((i, score))
    scores.sort(key = lambda item: (-item[1], item[0]))
    return scores[:top_k]
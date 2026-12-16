import json
import math
from pathlib import Path

import numpy as np

from solution import (
    change_coordinates,
    cosine_similarity,
    build_vocabulary,
    determinant,
    inverse_document_frequency,
    rank_documents,
    solve_cramer,
    term_frequency,
    tfidf_fit,
    tfidf_transform,
    tokenize
)


A6 = [[0, 6, 1], [1, 2, 0], [2, 1, 7]]
B6 = [[8, 1, 0], [1, 9, 1], [0, 1, 10]]
b6 = [-6, 17, 2]
P6 = [[1, 6], [1, 7]]
x6 = [6, 7]

det_A_answer = -45
det_B_answer = 702
x_answer = [-1, 2, 0]
c_answer = [0, 1]


def make_list(value):
    if isinstance(value, np.ndarray):
        value = value.tolist()

    result = []

    if isinstance(value, (list, tuple)):
        for item in value:
            result = result + make_list(item)
    else:
        result.append(value)

    return result


def absolute_error(answer, result):
    answer = make_list(answer)
    result = make_list(result)

    biggest = 0
    for i in range(len(answer)):
        error = abs(answer[i] - result[i])
        if error > biggest:
            biggest = error

    return biggest


def relative_error(answer, result):
    answer = make_list(answer)

    biggest = 0
    for value in answer:
        if abs(value) > biggest:
            biggest = abs(value)

    if biggest == 0:
        return None

    return absolute_error(answer, result) / biggest


def multiply_matrix_vector(matrix, vector):
    result = []

    for row in matrix:
        total = 0
        for i in range(len(row)):
            total = total + row[i] * vector[i]
        result.append(total)

    return result


def get_residual(matrix, solution, right_side):
    answer = multiply_matrix_vector(matrix, solution)
    result = []

    for i in range(len(answer)):
        result.append(answer[i] - right_side[i])

    return result


def show_result(name, answer, result):
    print(name)
    print("Ответ вручную:", answer)
    print("Ответ программы:", result)

    abs_err = absolute_error(answer, result)
    rel_err = relative_error(answer, result)

    print("Абсолютная ошибка:", format(abs_err, ".3e"))

    if rel_err is None:
        print("Относительная ошибка: не вычисляется")
    else:
        print("Относительная ошибка:", format(rel_err, ".3e"))


def part1():
    print("=== 1.1 Определитель ===")
    det = determinant(A6)
    show_result("det A", det_A_answer, det)

    print()
    print("=== 1.2 Метод Крамера ===")

    x = solve_cramer(B6, b6)
    det = determinant(B6)
    show_result("det B", det_B_answer, det)

    print("Решение системы:", x)
    show_result("x", x_answer, x)

    residual = get_residual(B6, x, b6)
    print("Невязка:", residual)

    print()
    print("=== 1.3 Координаты в новом базисе ===")

    c = change_coordinates(x6, P6)
    det = determinant(P6)
    show_result("det P", 1, det)
    show_result("Координаты c", c_answer, c)

    residual = get_residual(P6, c, x6)
    print("Невязка:", residual)


documents = [
    "The small bird sings near the tree.",
    "The bird flies high above the tree.",
    "The plane flies high above the house.",
    "The small bird watches the plane."
]

query = "small bird high"

tokens_answer = [
    ["the", "small", "bird", "sings", "near", "the", "tree"],
    ["the", "bird", "flies", "high", "above", "the", "tree"],
    ["the", "plane", "flies", "high", "above", "the", "house"],
    ["the", "small", "bird", "watches", "the", "plane"]
]

query_tokens_answer = ["small", "bird", "high"]

vocabulary_answer = [
    "above", "bird", "flies", "high", "house", "near",
    "plane", "sings", "small", "the", "tree", "watches"
]

df_answer = [2, 3, 2, 2, 1, 1, 2, 1, 2, 4, 2, 1]
ranking_answer = [3, 1, 0, 2]



def part3_main():
    print("=== 3.1 Токенизация и словарь ===")

    tokens = []
    for document in documents:
        tokens.append(tokenize(document))

    query_tokens = tokenize(query)

    for i in range(len(tokens)):
        print("Документ", i + 1, ":", tokens[i])
        print("Совпадает с ответом:", tokens[i] == tokens_answer[i])

    print("Токены запроса:", query_tokens)
    print("Совпадают с ответом:", query_tokens == query_tokens_answer)

    vocabulary = build_vocabulary(documents)
    print("Словарь:", vocabulary)

    words = list(vocabulary.keys())
    print("Слова совпадают:", words == vocabulary_answer)

    print()
    print("=== 3.2 TF ===")

    all_tokens = []
    for item in tokens:
        all_tokens.append(item)
    all_tokens.append(query_tokens)

    names = ["d1", "d2", "d3", "d4", "q"]

    for i in range(len(all_tokens)):
        tf = term_frequency(all_tokens[i], vocabulary)
        print("TF для", names[i], ":", tf)

    print()
    print("=== 3.3 IDF ===")

    idf = inverse_document_frequency(documents, vocabulary)
    print("Частоты слов по документам:", df_answer)
    print("IDF:", idf)

    print()
    print("=== 3.4 TF-IDF ===")

    vocab, idf, matrix = tfidf_fit(documents)
    query_vector = tfidf_transform([query], vocab, idf)

    print("Размер матрицы документов:", matrix.shape)
    print("Размер вектора запроса:", query_vector.shape)
    print("Матрица TF-IDF:")
    print(matrix)
    print("Вектор запроса:")
    print(query_vector)

    print()
    print("=== 3.5 Косинусная близость ===")

    a = np.array([1, 1, 2], dtype=float)
    b = np.array([2, 2, 1], dtype=float)

    cos = cosine_similarity(a, b)
    print("cos(a, b):", cos)
    print("Точное значение:", math.sqrt(6) / 3)

    cos = cosine_similarity(2 * a, b)
    print("cos(2a, b):", cos)

    zero = np.zeros(3)
    print("cos(0, b):", cosine_similarity(zero, b))

    print()
    print("=== 3.6 Ранжирование документов ===")

    ranking = rank_documents(query, matrix, vocab, idf, top_k=4)
    print("Результат поиска:", ranking)

    order = []
    for item in ranking:
        order.append(item[0])

    print("Порядок документов:", order)
    print("Порядок совпадает с ответом:", order == ranking_answer)

    return vocab, idf, matrix, ranking


def part3_experiments(vocab, idf, matrix, base_ranking):
    print()
    print("--- Эксперимент 1: повторяем слова запроса ---")

    doubled_query = "small small bird bird high high"
    result = rank_documents(doubled_query, matrix, vocab, idf, top_k=4)

    print("Новый запрос:", doubled_query)
    print("Результат:", result)

    old_order = []
    new_order = []

    for item in base_ranking:
        old_order.append(item[0])

    for item in result:
        new_order.append(item[0])

    print("Порядок не изменился:", old_order == new_order)

    print()
    print("--- Эксперимент 2: неизвестное слово ---")

    result = rank_documents("zzzzunknown", matrix, vocab, idf, top_k=4)
    print("Результат поиска:", result)

    print()
    print("--- Эксперимент 3: добавляем копию первого документа ---")

    documents5 = documents + [documents[0]]
    vocab5, idf5, matrix5 = tfidf_fit(documents5)

    print("Словарь не изменился:", vocab5 == vocab)
    print("IDF для нового набора документов:")

    for word in vocab:
        index = vocab[word]
        print(word, "старый IDF:", idf[index], "новый IDF:", idf5[index])

    result = rank_documents(query, matrix5, vocab5, idf5, top_k=5)
    print("Результат поиска:", result)

    print()
    print("--- Эксперимент 4: готовый корпус ---")

    folder = Path(__file__).resolve().parent
    file_path = folder / "data" / "documents.json"

    if not file_path.exists():
        print("Файл data/documents.json не найден.")
        print("Положите папку data рядом с этим файлом.")
        return

    file = open(file_path, "r", encoding="utf-8")
    other_documents = json.load(file)
    file.close()

    vocab2, idf2, matrix2 = tfidf_fit(other_documents)

    test_queries = ["matrix vector", "neural network", "cat"]

    for test_query in test_queries:
        print()
        print("Запрос:", test_query)

        results = rank_documents(test_query, matrix2, vocab2, idf2, top_k=3)

        for item in results:
            index = item[0]
            score = item[1]
            print(index, "Оценка:", round(score, 4))
            print("Текст:", other_documents[index])


def part3():
    vocab, idf, matrix, ranking = part3_main()
    part3_experiments(vocab, idf, matrix, ranking)


if __name__ == "__main__":
    part1()
    print()
    print("=" * 50)
    print()
    part3()
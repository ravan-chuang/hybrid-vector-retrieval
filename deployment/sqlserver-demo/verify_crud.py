import time
import uuid
import requests

BASE_URL = "http://127.0.0.1:5174"
TIMEOUT = 60
FTS_TIMEOUT = 60

session = requests.Session()

passed = 0
failed = 0
document_id = None

token = uuid.uuid4().hex[:12]
old_keyword = f"quartzalpha{token}"
new_keyword = f"quartzbeta{token}"

title = f"E2E Test {token}"

old_content = (
    f"{old_keyword} "
    "A distributed database uses replication "
    "and consensus to maintain fault tolerance."
)

new_content = (
    f"{new_keyword} "
    "Marine biology studies ocean ecosystems "
    "and the diversity of aquatic organisms."
)


def request(method, path, expected=200, **kwargs):
    response = session.request(
        method,
        BASE_URL + path,
        timeout=TIMEOUT,
        **kwargs,
    )

    if response.status_code != expected:
        raise RuntimeError(
            f"{method} {path}: "
            f"expected {expected}, "
            f"received {response.status_code}: "
            f"{response.text[:500]}"
        )

    return response


def check(name, condition):
    global passed, failed

    if condition:
        passed += 1
        print(f"[PASS] {name}")
    else:
        failed += 1
        print(f"[FAIL] {name}")

    return condition


def search(mode, query):
    payload = {
        "query": query,
        "top_k": 50,
    }

    if mode == "hybrid":
        payload.update({
            "corpus": "application",
            "lexical_backend": "postgresql_fts",
            "candidate_k": 100,
            "rrf_k": 60,
            "lexical_weight": 0.5,
            "dense_weight": 0.5,
        })

    response = request(
        "POST",
        f"/search/{mode}",
        json=payload,
    )

    return response.json()["results"]


def contains_document(results):
    return any(
        row["document_id"] == document_id
        for row in results
    )


def wait_for_lexical(query, expected):
    deadline = time.monotonic() + FTS_TIMEOUT

    while True:
        results = search("lexical", query)

        if contains_document(results) == expected:
            return True

        if time.monotonic() >= deadline:
            return False

        time.sleep(2)


def get_documents():
    return request(
        "GET",
        "/documents",
        params={"limit": 100, "offset": 0},
    ).json()


print("=== SQL SERVER CRUD E2E VERIFICATION ===")
print(f"API Proxy: {BASE_URL}")
print(f"Test token: {token}")
print()

try:
    baseline = get_documents()
    baseline_ids = {
        row["document_id"] for row in baseline
    }

    if len(baseline) != 30:
        raise RuntimeError(
            f"Expected 30 baseline documents, "
            f"found {len(baseline)}. "
            "Aborting before mutation."
        )

    check("Baseline: 30 documents", True)

    created = request(
        "POST",
        "/documents",
        expected=201,
        json={
            "title": title,
            "content": old_content,
            "author": "E2E Test",
            "source": f"e2e_{token}",
            "publication_year": 2026,
        },
    ).json()

    document_id = created["document_id"]

    check(
        "Create document",
        document_id not in baseline_ids
        and created["title"] == title
        and created["content"] == old_content,
    )

    if document_id in baseline_ids:
        document_id = None
        raise RuntimeError("Unexpected existing document ID")

    print(f"Test document ID: {document_id}")

    document = request(
        "GET",
        f"/documents/{document_id}",
    ).json()

    check(
        "Read document",
        document["content"] == old_content,
    )

    check(
        "Document count after creation",
        len(get_documents()) == 31,
    )

    check(
        "FTS indexes newly created document",
        wait_for_lexical(old_keyword, True),
    )

    vector_results = search("vector", old_content)

    check(
        "Vector retrieval after creation",
        contains_document(vector_results),
    )

    hybrid_results = search("hybrid", old_keyword)

    check(
        "Hybrid retrieval after creation",
        contains_document(hybrid_results),
    )

    updated = request(
        "PUT",
        f"/documents/{document_id}",
        json={"content": new_content},
    ).json()

    check(
        "Update document",
        updated["content"] == new_content,
    )

    document = request(
        "GET",
        f"/documents/{document_id}",
    ).json()

    check(
        "Read updated content",
        document["content"] == new_content,
    )

    check(
        "FTS indexes new keyword",
        wait_for_lexical(new_keyword, True),
    )

    check(
        "FTS removes old keyword",
        wait_for_lexical(old_keyword, False),
    )

    vector_results = search("vector", new_content)

    check(
        "Vector retrieval returns updated content",
        any(
            row["document_id"] == document_id
            and new_keyword in row["content"]
            and old_keyword not in row["content"]
            for row in vector_results
        ),
    )

    hybrid_results = search("hybrid", new_keyword)

    check(
        "Hybrid retrieval returns updated content",
        any(
            row["document_id"] == document_id
            and new_keyword in row["content"]
            for row in hybrid_results
        ),
    )

    request(
        "DELETE",
        f"/documents/{document_id}",
    )

    check("Delete document", True)

    request(
        "GET",
        f"/documents/{document_id}",
        expected=404,
    )

    check("Deleted document returns HTTP 404", True)

    check(
        "FTS removes deleted document",
        wait_for_lexical(new_keyword, False),
    )

    check(
        "Vector search excludes deleted document",
        not contains_document(
            search("vector", new_content)
        ),
    )

    check(
        "Hybrid search excludes deleted document",
        not contains_document(
            search("hybrid", new_keyword)
        ),
    )

    final_ids = {
        row["document_id"]
        for row in get_documents()
    }

    check(
        "Original 30 document IDs preserved",
        final_ids == baseline_ids,
    )

    for path in [
        "/statistics/overview",
        "/statistics/history",
        "/statistics/audit",
    ]:
        request("GET", path)
        check(f"Statistics API: {path}", True)

except Exception as exc:
    failed += 1
    print(f"[FAIL] Unexpected error: {exc}")

finally:
    if document_id is not None:
        try:
            response = session.get(
                BASE_URL + f"/documents/{document_id}",
                timeout=TIMEOUT,
            )

            if response.status_code == 200:
                document = response.json()

                if document.get("source") == f"e2e_{token}":
                    request(
                        "DELETE",
                        f"/documents/{document_id}",
                    )
                    print("[CLEANUP] Test document removed")
                else:
                    failed += 1
                    print("[CLEANUP FAIL] Ownership mismatch")

            elif response.status_code == 404:
                print("[CLEANUP] Test document already removed")

            else:
                failed += 1
                print("[CLEANUP FAIL]", response.status_code)

        except Exception as exc:
            failed += 1
            print(f"[CLEANUP FAIL] {exc}")

    print()
    print(f"RESULT: {passed} PASS / {failed} FAIL")
    print(
        "CRUD E2E: PASS"
        if failed == 0
        else "CRUD E2E: FAIL"
    )

raise SystemExit(0 if failed == 0 else 1)

"""The six 9B programs used for rescoring. Only top-level function names and whitespace are normalized, and unused bisect imports removed."""


def draft_a(lengths, count, waste):
    if count <= 0:
        return 0
    if waste < 0:
        return 0

    min_len = 1
    max_len = max(lengths)

    def can_cut(length):
        if length <= 0:
            return False
        total_pieces = 0
        for l in lengths:
            if l < length:
                continue
            total_pieces += (l - (length - 1) * waste) // length
            if total_pieces >= count:
                return True
        return total_pieces >= count

    lo, hi = min_len, max_len
    ans = 0

    while lo <= hi:
        mid = (lo + hi) // 2
        if can_cut(mid):
            ans = mid
            lo = mid + 1
        else:
            hi = mid - 1

    return ans


def draft_b(lengths, count, waste):
    def check(x):
        if x <= 0:
            return False
        total = 0
        for l in lengths:
            if l < x:
                continue
            q = (l - x) // (x + waste) + 1
            total += q
            if total >= count:
                return True
        return total >= count

    if count <= 0:
        return 0
    if not lengths:
        return 0

    min_len = min(lengths)
    if min_len < 1:
        return 0

    low = 1
    high = min_len
    ans = 0

    while low <= high:
        mid = (low + high) // 2
        if check(mid):
            ans = mid
            low = mid + 1
        else:
            high = mid - 1

    return ans


def combined(lengths, count, waste):
    if count <= 0:
        return 0
    if waste < 0:
        return 0

    min_len = 1
    max_len = max(lengths)

    def can_cut(x):
        if x <= 0:
            return False
        total = 0
        for l in lengths:
            if l < x:
                continue
            q = (l - x) // (x + waste) + 1
            total += q
            if total >= count:
                return True
        return total >= count

    lo, hi = min_len, max_len
    ans = 0

    while lo <= hi:
        mid = (lo + hi) // 2
        if can_cut(mid):
            ans = mid
            lo = mid + 1
        else:
            hi = mid - 1

    return ans


def reverse(lengths, count, waste):
    def check(length):
        if length <= 0:
            return False
        total_pieces = 0
        for l in lengths:
            if l < length:
                continue
            total_pieces += (l - (length - 1) * waste) // length
            if total_pieces >= count:
                return True
        return total_pieces >= count

    if count <= 0:
        return 0
    if not lengths:
        return 0

    min_len = min(lengths)
    if min_len < 1:
        return 0

    low = 1
    high = min_len
    ans = 0

    while low <= high:
        mid = (low + high) // 2
        if check(mid):
            ans = mid
            low = mid + 1
        else:
            high = mid - 1

    return ans


def previous(lengths, count, waste):
    def check(length):
        if length <= 0:
            return False
        total_pieces = 0
        for l in lengths:
            if l < length:
                continue
            pieces = 0
            remaining = l
            while remaining >= length:
                pieces += 1
                remaining -= length
                if pieces > 1:
                    remaining -= waste
            total_pieces += pieces
        return total_pieces >= count

    if not lengths or count <= 0:
        return 0

    min_len = 1
    max_len = max(lengths)
    if max_len < 1:
        return 0

    low = 1
    high = max_len
    result = 0

    while low <= high:
        mid = (low + high) // 2
        if check(mid):
            result = mid
            low = mid + 1
        else:
            high = mid - 1

    return result


def one_change(lengths, count, waste):
    def check(x):
        if x <= 0:
            return False
        total = 0
        for l in lengths:
            if l < x:
                continue
            q = (l - x) // (x + waste) + 1
            total += q
            if total >= count:
                return True
        return total >= count

    if not lengths or count <= 0:
        return 0

    min_len = 1
    max_len = max(lengths)
    if max_len < 1:
        return 0

    low = 1
    high = max_len
    result = 0

    while low <= high:
        mid = (low + high) // 2
        if check(mid):
            result = mid
            low = mid + 1
        else:
            high = mid - 1

    return result

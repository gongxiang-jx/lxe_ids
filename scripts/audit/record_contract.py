"""Declared-record checker extracted from the editorial audit."""
def check_trace(trace):
    """Follow declared artifact ancestry and check owners, labels, hashes/versions.

    This checks the completeness of the submitted graph, not undeclared access
    outside it. Node identifiers and hashes cannot authenticate past timestamps.
    """
    nodes = trace['nodes']
    problems = []
    def ancestors(node, stack=()):
        if node in stack: raise ValueError('Dependency cycle')
        if node not in nodes: raise ValueError('Missing parent')
        result = set(nodes[node].get('information', []))
        for parent in nodes[node].get('parents', []):
            result |= ancestors(parent, stack+(node,))
        return result
    for op in trace['operations']:
        if op['observed_owner'] != op['required_owner']:
            problems.append([op['id'], 'owner_mismatch'])
        consumed = set()
        for node in op['inputs']: consumed |= ancestors(node)
        if consumed & set(op['forbidden_information']):
            problems.append([op['id'], 'forbidden_ancestor_information'])
        if not consumed <= set(op['allowed_information']):
            problems.append([op['id'], 'outside_allowed_information'])
        if not set(op['observed_consumers']) <= set(op['permitted_consumers']):
            problems.append([op['id'], 'forbidden_consumer'])
        for node, expected in op['frozen_inputs'].items():
            if nodes[node].get('sha256') != expected:
                problems.append([op['id'], 'frozen_hash_mismatch'])
        if op['contract_version'] != trace['contract_version']:
            problems.append([op['id'], 'contract_version_mismatch'])
    return problems

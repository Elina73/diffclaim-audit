from __future__ import annotations

from llm.answerer import Answerer
from functools import partial
import concurrent.futures
from logging import Logger

def parallel_execute(left_answer: Answerer, right_answer: Answerer, question: str, logger: Logger | None = None):

    def _info(message: str):
        if logger is None:
            return 
        logger.info(message)

    futures_dict = {}
    # Create a ThreadPoolExecutor
    result_map = {}
    left_func = partial(left_answer.generate_response, question=question)
    right_func = partial(right_answer.generate_response, question=question)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as executor:
        # Submit tasks to the executor and store them in the dictionary with unique job IDs
        for name, func in zip(['left', 'right'], [left_func, right_func]):
            future = executor.submit(func)
            futures_dict[future] = name  # Assign a unique job ID

        # Retrieve and print results as they are completed
        for future in concurrent.futures.as_completed(futures_dict):
            name = futures_dict[future]
            try:
                result = future.result()
                result_map[name] = result
            except Exception as e:
                print(f"{name}: Failed with {e}")
                _info(f"{name}: Failed with {e}")
                # need to raise this error. 
                raise e
    return result_map['left'], result_map['right']

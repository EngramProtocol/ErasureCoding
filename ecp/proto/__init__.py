"""Prototype of the storage path (round 3, experiment E5).

codec     systematic Reed-Solomon fragments through zfec
merkle    commitment to the n fragments of an object, one proof per fragment
provider  one storage provider: an HTTP server on 127.0.0.1, fragments on disk
fleet     starts, crashes, pauses and restarts provider processes
client    upload, and retrieval that verifies every fragment before decoding
"""

FROM ubuntu:24.04 AS extractor

COPY mssql-server-fts.deb /tmp/mssql-server-fts.deb

RUN mkdir -p /fts-root \
    && dpkg-deb -x /tmp/mssql-server-fts.deb /fts-root

FROM mcr.microsoft.com/mssql/server:2025-latest

USER root

COPY --from=extractor \
    /fts-root/opt/mssql/lib/sqlservr.fts.sfp \
    /opt/mssql/lib/sqlservr.fts.sfp

COPY --from=extractor \
    /fts-root/opt/mssql/misc/semanticsdb.bak \
    /opt/mssql/misc/semanticsdb.bak

RUN chown mssql:mssql \
    /opt/mssql/lib/sqlservr.fts.sfp \
    /opt/mssql/misc/semanticsdb.bak

USER mssql

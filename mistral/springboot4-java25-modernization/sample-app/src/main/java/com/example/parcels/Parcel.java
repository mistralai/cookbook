package com.example.parcels;

import java.time.LocalDate;
import java.util.List;

/** One parcel of a shipment: its position, its items and its shipping date. */
public record Parcel(int number, List<String> items, LocalDate shipDate) {}

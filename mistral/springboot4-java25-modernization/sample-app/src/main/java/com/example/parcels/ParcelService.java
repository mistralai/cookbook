package com.example.parcels;

import java.time.LocalDate;
import java.time.format.DateTimeParseException;
import java.util.ArrayList;
import java.util.List;

import org.springframework.stereotype.Service;

@Service
public class ParcelService {

    static final int MAX_ITEMS_PER_PARCEL = 3;

    /** Splits the items into parcels of at most three items, in order. */
    public List<Parcel> pack(List<String> items, String shipDate) {
        LocalDate date = parseDate(shipDate);
        List<Parcel> parcels = new ArrayList<>();
        for (int start = 0; start < items.size(); start += MAX_ITEMS_PER_PARCEL) {
            int end = Math.min(start + MAX_ITEMS_PER_PARCEL, items.size());
            List<String> batch = List.copyOf(items.subList(start, end));
            parcels.add(new Parcel(parcels.size() + 1, batch, date));
        }
        return List.copyOf(parcels);
    }

    private static LocalDate parseDate(String value) {
        try {
            return LocalDate.parse(value);
        } catch (DateTimeParseException e) {
            throw new IllegalArgumentException("Invalid shipping date: " + value);
        }
    }
}
